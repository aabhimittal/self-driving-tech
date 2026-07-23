"""Face detection front-end and the detect→align→clip preprocessor.

A production FaceSentry pipeline needs to find and align the face before the
recognition and liveness stages run. This module defines a small detector
interface and adapters:

* :class:`WholeFrameDetector` — dependency-free; treats the whole frame as one
  canonically-placed face. Useful for already-cropped inputs, the synthetic
  clips, and tests.
* :class:`MTCNNDetector` / :class:`RetinaFaceDetector` — thin wrappers around the
  real detectors (``facenet-pytorch`` / ``mtcnn`` and ``insightface``). Their ML
  dependencies are imported lazily and an underlying ``model`` can be injected,
  so importing this module never requires them and the wrappers stay testable.

The key function is :func:`align_clip`, which detects **once** (on the temporal
mean frame) and applies the *same* warp to every frame. Detecting per-frame would
add sub-pixel jitter that corrupts the rPPG pulse; a single stable transform
keeps the blood-flow signal intact while still delivering an aligned crop to the
embedder.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Protocol, runtime_checkable

import numpy as np

from .alignment import align_face, reference_landmarks, similarity_transform, warp_affine
from .types import FrameSequence


@dataclass
class FaceBox:
    """A detected face: bounding box, 5 landmarks, and a confidence score."""

    bbox: np.ndarray  # (4,) x1, y1, x2, y2 in pixels
    landmarks: np.ndarray  # (5, 2) left-eye, right-eye, nose, left-mouth, right-mouth
    score: float = 1.0

    def __post_init__(self) -> None:
        self.bbox = np.asarray(self.bbox, dtype=np.float64).reshape(4)
        self.landmarks = np.asarray(self.landmarks, dtype=np.float64).reshape(5, 2)


@runtime_checkable
class FaceDetector(Protocol):
    """Anything that turns an image into a list of :class:`FaceBox` (best first)."""

    def detect(self, image: np.ndarray) -> List[FaceBox]:
        ...


def _to_uint8(image: np.ndarray) -> np.ndarray:
    """Real detectors expect an 8-bit RGB image; our frames are float [0, 1]."""
    return np.clip(np.asarray(image, dtype=np.float64) * 255.0, 0, 255).astype(np.uint8)


class WholeFrameDetector:
    """Treat the entire frame as one canonically-placed face (no dependencies).

    Landmarks are the ArcFace template scaled to the image, so aligning becomes a
    resize to the canonical crop — exactly what pre-cropped inputs and the
    synthetic generators need.
    """

    def detect(self, image: np.ndarray) -> List[FaceBox]:
        h, w = np.asarray(image).shape[:2]
        # Template is defined on a 112-square; map it onto this image's extent.
        lm = reference_landmarks(112).copy()
        lm[:, 0] *= w / 112.0
        lm[:, 1] *= h / 112.0
        return [FaceBox(bbox=[0, 0, w, h], landmarks=lm, score=1.0)]


class MTCNNDetector:
    """Adapter for MTCNN (``facenet-pytorch`` or the ``mtcnn`` package).

    Args:
        model: A pre-built detector to wrap. If omitted, one is created lazily
            (which requires the optional dependency). Injecting a model keeps the
            adapter usable in tests without the heavyweight package.
        backend: ``"facenet-pytorch"`` or ``"mtcnn"`` — which library to load when
            ``model`` is not supplied.
    """

    def __init__(self, model=None, *, backend: str = "facenet-pytorch") -> None:
        self.backend = backend
        self.model = model if model is not None else self._load(backend)

    @staticmethod
    def _load(backend: str):  # pragma: no cover - requires optional deps
        if backend == "facenet-pytorch":
            try:
                from facenet_pytorch import MTCNN  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "MTCNNDetector(backend='facenet-pytorch') needs facenet-pytorch: "
                    "`pip install facenet-pytorch` (or pass model=)."
                ) from exc
            return MTCNN(keep_all=True)
        if backend == "mtcnn":
            try:
                from mtcnn import MTCNN  # type: ignore
            except ImportError as exc:
                raise ImportError(
                    "MTCNNDetector(backend='mtcnn') needs mtcnn: "
                    "`pip install mtcnn` (or pass model=)."
                ) from exc
            return MTCNN()
        raise ValueError(f"unknown MTCNN backend {backend!r}")

    def detect(self, image: np.ndarray) -> List[FaceBox]:
        img = _to_uint8(image)
        if self.backend == "facenet-pytorch":
            boxes, probs, landmarks = self.model.detect(img, landmarks=True)
            if boxes is None:
                return []
            out = []
            for b, p, lm in zip(boxes, probs, landmarks):
                out.append(FaceBox(bbox=b, landmarks=lm, score=float(p)))
            return out
        # `mtcnn` package: list of {'box':[x,y,w,h], 'confidence':.., 'keypoints':{...}}
        results = self.model.detect_faces(img)
        out = []
        for r in results:
            x, y, w, h = r["box"]
            kp = r["keypoints"]
            lm = np.array([kp["left_eye"], kp["right_eye"], kp["nose"],
                           kp["mouth_left"], kp["mouth_right"]], dtype=np.float64)
            out.append(FaceBox(bbox=[x, y, x + w, y + h], landmarks=lm, score=float(r["confidence"])))
        return out


class RetinaFaceDetector:
    """Adapter for RetinaFace via ``insightface`` (``FaceAnalysis``).

    Args:
        model: A prepared ``insightface.app.FaceAnalysis`` (or compatible object
            exposing ``get(img)`` with ``.bbox``/``.kps``/``.det_score``). If
            omitted it is created lazily (optional dependency).
    """

    def __init__(self, model=None) -> None:
        self.model = model if model is not None else self._load()

    @staticmethod
    def _load():  # pragma: no cover - requires optional deps
        try:
            from insightface.app import FaceAnalysis  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "RetinaFaceDetector needs insightface: `pip install insightface "
                "onnxruntime` (or pass model=)."
            ) from exc
        app = FaceAnalysis(allowed_modules=["detection"])
        app.prepare(ctx_id=-1)
        return app

    def detect(self, image: np.ndarray) -> List[FaceBox]:
        faces = self.model.get(_to_uint8(image))
        out = []
        for f in faces:
            out.append(FaceBox(bbox=f.bbox, landmarks=f.kps, score=float(getattr(f, "det_score", 1.0))))
        return out


def _largest(boxes: List[FaceBox]) -> FaceBox:
    """Pick the biggest detected face (the subject, not a bystander)."""
    def area(b: FaceBox) -> float:
        x1, y1, x2, y2 = b.bbox
        return max(x2 - x1, 0) * max(y2 - y1, 0)
    return max(boxes, key=area)


def align_clip(
    clip: FrameSequence,
    detector: Optional[FaceDetector] = None,
    *,
    output_size: int = 112,
) -> FrameSequence:
    """Detect the face once and align every frame with the same transform.

    Detecting on the temporal mean frame (and reusing that single warp) keeps the
    crop rock-steady across time, which is what the rPPG stage needs — per-frame
    re-detection would inject motion that looks like (or destroys) a pulse.

    Args:
        clip: The raw input clip.
        detector: A :class:`FaceDetector`; defaults to :class:`WholeFrameDetector`.
        output_size: Aligned crop side length (112 ArcFace, 160 FaceNet).

    Returns:
        A new :class:`FrameSequence` of aligned ``output_size x output_size``
        frames, preserving ``fps`` and ``subject_id``.

    Raises:
        ValueError: if no face is detected in the clip.
    """
    detector = detector or WholeFrameDetector()
    boxes = detector.detect(clip.mean_frame())
    if not boxes:
        raise ValueError("no face detected in clip")
    landmarks = _largest(boxes).landmarks
    M = similarity_transform(landmarks, reference_landmarks(output_size))
    aligned = np.stack([
        warp_affine(clip.frames[i], M, (output_size, output_size))
        for i in range(clip.num_frames)
    ])
    return FrameSequence(frames=aligned, fps=clip.fps, subject_id=clip.subject_id)
