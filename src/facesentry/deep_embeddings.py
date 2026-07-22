"""Production face-recognition backbone: ArcFace / FaceNet via ONNX Runtime.

The default :class:`~facesentry.embeddings.FaceEmbedder` is a dependency-free
stand-in that demonstrates the *recognise-then-prove-liveness* flow. For real
deployments you want a trained backbone. :class:`OnnxFaceEmbedder` wraps any ONNX
face-recognition model (ArcFace/glint360k, FaceNet, MobileFaceNet, …) behind the
exact same ``embed(clip_or_image) -> L2-normalised vector`` interface, so it drops
straight into :class:`~facesentry.embeddings.FaceGallery` and
:class:`~facesentry.pipeline.FaceVerifier`::

    from facesentry import FaceVerifier
    from facesentry.deep_embeddings import OnnxFaceEmbedder

    embedder = OnnxFaceEmbedder.arcface("models/arcface_r100.onnx")
    verifier = FaceVerifier(embedder=embedder, recognition_threshold=0.35)

Recognition backbones expect a **tightly cropped, aligned** face at a fixed size;
do detection + 5-point alignment upstream (e.g. RetinaFace/MTCNN) and pass the
aligned crop (or a clip of them) in. This module only handles the
preprocess → infer → L2-normalise step.

`onnxruntime` is an optional dependency (declared under the ``onnx`` extra:
``pip install ".[onnx]"``). It is imported lazily, and a ``session`` can be
injected directly, so importing this module never requires onnxruntime.
"""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .embeddings import _resize_mean
from .types import FrameSequence


def _resize_square(image_hwc: np.ndarray, size: int) -> np.ndarray:
    """Area-resize an ``(H, W, 3)`` image to ``(size, size, 3)``, per channel."""
    return np.stack([_resize_mean(image_hwc[..., c], size) for c in range(3)], axis=-1)


def _make_session(model_path: str, providers: Optional[Sequence[str]]):
    """Lazily construct an onnxruntime InferenceSession (optional dependency)."""
    try:
        import onnxruntime as ort  # type: ignore
    except ImportError as exc:  # pragma: no cover - exercised only without ORT
        raise ImportError(
            "OnnxFaceEmbedder needs onnxruntime. Install it with "
            '`pip install ".[onnx]"` (or pass a pre-built `session=`).'
        ) from exc
    return ort.InferenceSession(
        model_path, providers=list(providers) if providers else None
    )


class OnnxFaceEmbedder:
    """Run an ONNX face-recognition model and return an L2-normalised embedding.

    Args:
        model_path: Path to a ``.onnx`` recognition model. Optional if ``session``
            is supplied.
        session: A pre-built inference session (anything exposing onnxruntime's
            ``get_inputs()`` and ``run()``). Handy for testing and for sharing one
            session across embedders. Takes precedence over ``model_path``.
        input_size: Square model input side length (ArcFace 112, FaceNet 160).
        layout: ``"NCHW"`` (channel-first, most ONNX models) or ``"NHWC"``.
        color: ``"RGB"`` (FaceSentry's convention) or ``"BGR"`` if the model was
            trained on BGR inputs.
        mean, std: Applied as ``(pixel_0_255 - mean) / std`` before inference.
        standardize: If True, per-image whitening ``(x - x.mean()) / x.std()`` is
            used instead of ``mean``/``std`` (common for FaceNet).
        normalize_output: L2-normalise the embedding (recommended; cosine metric).
        providers: onnxruntime execution providers, e.g.
            ``["CUDAExecutionProvider", "CPUExecutionProvider"]``.
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        session=None,
        input_size: int = 112,
        layout: str = "NCHW",
        color: str = "RGB",
        mean: float = 127.5,
        std: float = 127.5,
        standardize: bool = False,
        normalize_output: bool = True,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        if session is None and model_path is None:
            raise ValueError("provide either model_path or session")
        if layout not in ("NCHW", "NHWC"):
            raise ValueError(f"layout must be 'NCHW' or 'NHWC', got {layout!r}")
        if color not in ("RGB", "BGR"):
            raise ValueError(f"color must be 'RGB' or 'BGR', got {color!r}")

        self.session = session if session is not None else _make_session(model_path, providers)
        self.input_size = int(input_size)
        self.layout = layout
        self.color = color
        self.mean = float(mean)
        self.std = float(std)
        self.standardize = bool(standardize)
        self.normalize_output = bool(normalize_output)
        # Cache the input tensor name from the model graph.
        self._input_name = self.session.get_inputs()[0].name

    # -- presets -------------------------------------------------------------
    @classmethod
    def arcface(cls, model_path: Optional[str] = None, **kwargs) -> "OnnxFaceEmbedder":
        """ArcFace-style preset: 112x112, BGR, ``(x-127.5)/127.5``, NCHW."""
        defaults = dict(input_size=112, layout="NCHW", color="BGR", mean=127.5, std=127.5)
        defaults.update(kwargs)
        return cls(model_path, **defaults)

    @classmethod
    def facenet(cls, model_path: Optional[str] = None, **kwargs) -> "OnnxFaceEmbedder":
        """FaceNet-style preset: 160x160, RGB, per-image standardisation, NHWC."""
        defaults = dict(input_size=160, layout="NHWC", color="RGB", standardize=True)
        defaults.update(kwargs)
        return cls(model_path, **defaults)

    # -- pipeline ------------------------------------------------------------
    def preprocess(self, image_hwc: np.ndarray) -> np.ndarray:
        """Turn an ``(H, W, 3)`` float image in ``[0, 1]`` into a model input batch."""
        image = np.asarray(image_hwc, dtype=np.float64)
        resized = _resize_square(image, self.input_size)
        if self.color == "BGR":
            resized = resized[..., ::-1]
        pixels = resized * 255.0
        if self.standardize:
            std = pixels.std()
            pixels = (pixels - pixels.mean()) / (std if std > 1e-6 else 1.0)
        else:
            pixels = (pixels - self.mean) / self.std
        if self.layout == "NCHW":
            batch = np.transpose(pixels, (2, 0, 1))[None, ...]  # (1, 3, H, W)
        else:
            batch = pixels[None, ...]  # (1, H, W, 3)
        return np.ascontiguousarray(batch, dtype=np.float32)

    def _select_face(self, clip_or_image) -> np.ndarray:
        if isinstance(clip_or_image, FrameSequence):
            return clip_or_image.mean_frame()
        image = np.asarray(clip_or_image, dtype=np.float64)
        if image.ndim == 4:  # (T, H, W, 3)
            return image.mean(axis=0)
        return image

    def embed(self, clip_or_image) -> np.ndarray:
        """Return the (optionally L2-normalised) embedding for a clip or image."""
        batch = self.preprocess(self._select_face(clip_or_image))
        outputs = self.session.run(None, {self._input_name: batch})
        vec = np.asarray(outputs[0], dtype=np.float64).ravel()
        if self.normalize_output:
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
        return vec
