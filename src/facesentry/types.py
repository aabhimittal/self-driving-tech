"""Core data structures shared across the FaceSentry pipeline.

Everything downstream speaks in terms of a :class:`FrameSequence` (a short clip
of a face) and the structured result objects produced by the recognition and
anti-fraud stages. Keeping these in one place means the signal extractors, the
fusion logic and the CLI all agree on a single vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# A facial sub-region expressed as fractional bounds of the crop:
#   (row_start, row_end, col_start, col_end) with each value in [0, 1].
# Fractional bounds keep the regions resolution-independent.
Region = Tuple[float, float, float, float]

# Default forehead / left-cheek / right-cheek regions. These three areas are
# well perfused and spatially separated, which is exactly what the multi-region
# rPPG coherence check needs: a real pulse shows up in all three in lock-step.
DEFAULT_REGIONS: Dict[str, Region] = {
    "forehead": (0.10, 0.28, 0.30, 0.70),
    "left_cheek": (0.45, 0.68, 0.12, 0.38),
    "right_cheek": (0.45, 0.68, 0.62, 0.88),
}


@dataclass
class FrameSequence:
    """A short clip of a single face.

    Attributes:
        frames: Array of shape ``(T, H, W, 3)`` with float values in ``[0, 1]``.
            ``T`` is the number of frames, ordered in time.
        fps: Capture rate in frames per second. Needed to convert the pulse
            frequency into beats-per-minute and to band-pass the rPPG signal.
        subject_id: Optional ground-truth / claimed identity, useful for demos
            and evaluation. The pipeline never trusts this for a decision.
    """

    frames: np.ndarray
    fps: float = 30.0
    subject_id: Optional[str] = None

    def __post_init__(self) -> None:
        arr = np.asarray(self.frames, dtype=np.float64)
        if arr.ndim != 4 or arr.shape[-1] != 3:
            raise ValueError(
                "frames must have shape (T, H, W, 3); got "
                f"{arr.shape!r}"
            )
        if arr.shape[0] < 2:
            raise ValueError("a FrameSequence needs at least 2 frames")
        # Clip defensively so downstream math never sees out-of-gamut values.
        self.frames = np.clip(arr, 0.0, 1.0)
        if self.fps <= 0:
            raise ValueError("fps must be positive")

    @property
    def num_frames(self) -> int:
        return int(self.frames.shape[0])

    @property
    def height(self) -> int:
        return int(self.frames.shape[1])

    @property
    def width(self) -> int:
        return int(self.frames.shape[2])

    def mean_frame(self) -> np.ndarray:
        """Temporal average — a stable, low-noise still for recognition."""
        return self.frames.mean(axis=0)

    def region_pixels(self, region: Region) -> np.ndarray:
        """Return the ``(T, n_pixels, 3)`` stack of pixels inside ``region``."""
        r0, r1, c0, c1 = region
        h, w = self.height, self.width
        rs, re = int(r0 * h), max(int(r1 * h), int(r0 * h) + 1)
        cs, ce = int(c0 * w), max(int(c1 * w), int(c0 * w) + 1)
        patch = self.frames[:, rs:re, cs:ce, :]
        return patch.reshape(self.num_frames, -1, 3)


@dataclass
class LivenessSignals:
    """The raw evidence extracted before fusion.

    Every field is scaled to roughly ``[0, 1]`` so weights in the fuser stay
    interpretable. See ``docs/facesentry/novel-techniques.md`` for the physical meaning.
    """

    pulse_strength: float  # spectral SNR of the rPPG pulse (higher = clearer)
    pulse_coherence: float  # cross-region agreement of that pulse (higher = live)
    spectral_artifact: float  # print/screen/moire energy (higher = spoof)
    reflectance_consistency: float  # 3D-surface-like shading (higher = live)
    cross_consistency: float  # the novel PSCC agreement term (higher = live)
    dominant_bpm: float  # estimated heart rate; diagnostic only

    def as_dict(self) -> Dict[str, float]:
        return {
            "pulse_strength": self.pulse_strength,
            "pulse_coherence": self.pulse_coherence,
            "spectral_artifact": self.spectral_artifact,
            "reflectance_consistency": self.reflectance_consistency,
            "cross_consistency": self.cross_consistency,
            "dominant_bpm": self.dominant_bpm,
        }


@dataclass
class LivenessResult:
    """Outcome of the anti-fraud stage."""

    is_live: bool
    liveness_score: float  # calibrated probability-like score in [0, 1]
    signals: LivenessSignals
    reasons: List[str] = field(default_factory=list)


@dataclass
class RecognitionResult:
    """Outcome of the identity stage."""

    similarity: float  # cosine similarity to the matched gallery entry, [-1, 1]
    matched: bool
    subject_id: Optional[str] = None  # who we think it is (or verified against)


@dataclass
class VerificationResult:
    """The end-to-end decision returned to a caller."""

    verified: bool
    decision: str  # human-readable summary, e.g. "REJECT: replay attack"
    trust_score: float  # combined identity+liveness confidence in [0, 1]
    liveness: LivenessResult
    recognition: RecognitionResult
    threshold: float

    def summary(self) -> str:
        return (
            f"{self.decision} | trust={self.trust_score:.2f} "
            f"| live={self.liveness.liveness_score:.2f} "
            f"| id_sim={self.recognition.similarity:.2f}"
        )
