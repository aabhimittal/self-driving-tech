"""Spectral artifact detection.

Print and screen presentation attacks leave fingerprints in the 2D Fourier
spectrum that a genuine face does not: halftone dot patterns, LCD/OLED sub-pixel
grids and moire interference all concentrate energy at high radial frequencies,
often in sharp peaks. A natural face, by contrast, has a smooth, roughly
``1/f`` spectrum with most energy near DC.

``spectral_artifact_score`` collapses this into a single ``[0, 1]`` value where
higher means *more* spoof-like. Two independent bits of evidence are combined:

1. **High-frequency energy fraction** — how much spectral energy sits in the
   outer radial band. Screens/prints push this up.
2. **Spectral peakiness** — the strongest isolated high-frequency peak relative
   to the local background, which catches periodic moire even when the total
   high-frequency energy is modest.
"""

from __future__ import annotations

import numpy as np

from .embeddings import _to_gray


def _radial_profile(power: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average power as a function of (integer) radius from the spectrum centre."""
    h, w = power.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy - cy, xx - cx).astype(int)
    tbin = np.bincount(r.ravel(), power.ravel())
    counts = np.bincount(r.ravel())
    counts = np.maximum(counts, 1)
    return tbin / counts, r


def spectral_artifact_score(image: np.ndarray) -> float:
    """Return a spoof-artifact score in ``[0, 1]`` for one frame or image.

    Args:
        image: ``(H, W)`` grayscale or ``(H, W, 3)`` colour, values in ``[0, 1]``.
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 3:
        image = _to_gray(image)

    # Window to suppress edge-wrap leakage that would masquerade as high-freq energy.
    h, w = image.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    spectrum = np.fft.fftshift(np.fft.fft2((image - image.mean()) * win))
    power = np.abs(spectrum) ** 2

    profile, r = _radial_profile(power)
    r_max = len(profile) - 1
    if r_max < 4:
        return 0.0

    total = profile.sum() + 1e-12
    # (1) Fraction of energy beyond 55% of the max radius = the "high band".
    hf_start = int(0.55 * r_max)
    hf_fraction = profile[hf_start:].sum() / total

    # (2) Peakiness: strongest high-band ring vs the median high-band ring.
    hf = profile[hf_start:]
    med = np.median(hf) + 1e-12
    peakiness = float(hf.max() / med) if hf.size else 1.0

    # Squash each cue to [0, 1] and combine. The constants are chosen so a smooth
    # natural spectrum scores near 0 and a strong moire grid saturates near 1.
    hf_term = np.tanh(6.0 * hf_fraction)
    peak_term = np.tanh(0.25 * max(peakiness - 2.0, 0.0))
    score = 0.6 * hf_term + 0.4 * peak_term
    return float(np.clip(score, 0.0, 1.0))


def mean_spectral_artifact(frames: np.ndarray, max_samples: int = 12) -> float:
    """Average the artifact score over a handful of frames for stability."""
    frames = np.asarray(frames, dtype=np.float64)
    n = frames.shape[0]
    idx = np.linspace(0, n - 1, min(max_samples, n)).astype(int)
    return float(np.mean([spectral_artifact_score(frames[i]) for i in idx]))
