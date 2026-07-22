"""Face recognition: turn a clip into an identity embedding and match it.

FaceSentry's contribution is the anti-fraud layer, not a new face-recognition
backbone, so the embedder here is intentionally lightweight and dependency-free:
a downscaled luminance signature concatenated with a gradient-orientation
histogram, L2-normalised. It is stable per identity and separable across
identities — enough to demonstrate the *recognise-then-prove-liveness* flow and
to plug a production embedder (ArcFace, FaceNet, …) in behind the same interface.

To swap in a real model, implement ``embed`` to return an L2-normalised vector
and keep :class:`FaceGallery` unchanged.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from .types import FrameSequence


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two vectors, robust to zero norms."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def _to_gray(image: np.ndarray) -> np.ndarray:
    """Rec. 601 luma from an ``(H, W, 3)`` float image."""
    return image[..., 0] * 0.299 + image[..., 1] * 0.587 + image[..., 2] * 0.114


def _resize_mean(gray: np.ndarray, out: int) -> np.ndarray:
    """Area-average downscale to ``out x out`` (vectorised, numpy-only)."""
    h, w = gray.shape
    row_idx = np.linspace(0, h, out + 1).astype(int)
    col_idx = np.linspace(0, w, out + 1).astype(int)
    row_cnt = np.maximum(np.diff(row_idx), 1)
    col_cnt = np.maximum(np.diff(col_idx), 1)
    # Sum contiguous groups of rows, then of columns, and divide by group sizes.
    rows_summed = np.add.reduceat(gray, row_idx[:-1], axis=0) / row_cnt[:, None]
    small = np.add.reduceat(rows_summed, col_idx[:-1], axis=1) / col_cnt[None, :]
    return small


class FaceEmbedder:
    """Deterministic, numpy-only face embedder.

    Args:
        grid: Side length of the per-channel downsampled signature grid. Small
            enough to cancel high-frequency spoof artifacts, large enough to keep
            the low-frequency identity texture.
    """

    def __init__(self, grid: int = 14) -> None:
        self.grid = grid

    def embed(self, clip_or_image) -> np.ndarray:
        """Return an L2-normalised embedding for a clip or a single frame.

        Identity lives in the *low* spatial frequencies and the *colour* of the
        face, so we build the descriptor from a per-channel downsampled frame:

        * **Low-pass (downsample).** Presentation attacks add high-frequency
          structure (print/screen moire, GAN checkerboards, sensor noise) that
          would corrupt the embedding; block-averaging cancels it while the
          low-frequency identity survives.
        * **Per-channel colour.** Skin tone / colour balance is strongly
          identity-bearing, so we keep all three channels rather than collapsing
          to luma (which made different people look alike).
        * **Global-brightness normalisation.** Dividing by mean brightness makes
          the embedding robust to the global dimming/flicker that masks and
          replays introduce.

        The upshot: a spoof of Alice still *matches* Alice, so it is rejected by
        the liveness stage (the interesting failure) rather than by a recognition
        miss (the trivial one).
        """
        if isinstance(clip_or_image, FrameSequence):
            image = clip_or_image.mean_frame()
        else:
            image = np.asarray(clip_or_image, dtype=np.float64)
            if image.ndim == 4:  # (T, H, W, 3)
                image = image.mean(axis=0)

        brightness = float(image.mean()) + 1e-6
        image = image / brightness  # illumination / global-scale robustness
        channels = [_resize_mean(image[..., c], self.grid).ravel() for c in range(3)]
        signature = np.concatenate(channels)
        signature = signature - signature.mean()  # robust to additive offset
        norm = np.linalg.norm(signature)
        return signature / norm if norm > 0 else signature


class FaceGallery:
    """An enrolment store supporting 1:1 verification and 1:N identification."""

    def __init__(self, embedder: Optional[FaceEmbedder] = None) -> None:
        self.embedder = embedder or FaceEmbedder()
        self._embeddings: Dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self._embeddings)

    def enroll(self, subject_id: str, clip_or_image) -> np.ndarray:
        """Register (or overwrite) a subject and return their embedding."""
        emb = self.embedder.embed(clip_or_image)
        self._embeddings[subject_id] = emb
        return emb

    def verify(self, subject_id: str, clip_or_image, threshold: float = 0.5) -> Tuple[bool, float]:
        """1:1 check against a claimed identity. Returns ``(matched, similarity)``."""
        if subject_id not in self._embeddings:
            return False, 0.0
        sim = cosine_similarity(self.embedder.embed(clip_or_image), self._embeddings[subject_id])
        return sim >= threshold, sim

    def identify(self, clip_or_image, threshold: float = 0.5) -> Tuple[Optional[str], float]:
        """1:N search. Returns the best ``(subject_id, similarity)`` above threshold."""
        if not self._embeddings:
            return None, 0.0
        probe = self.embedder.embed(clip_or_image)
        best_id, best_sim = None, -1.0
        for sid, emb in self._embeddings.items():
            sim = cosine_similarity(probe, emb)
            if sim > best_sim:
                best_id, best_sim = sid, sim
        if best_sim >= threshold:
            return best_id, best_sim
        return None, best_sim
