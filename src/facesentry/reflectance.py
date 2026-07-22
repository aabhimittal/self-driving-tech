"""Reflectance / specular consistency cue.

A real face is a curved, semi-glossy 3D surface. As the head and lighting shift
by tiny amounts, specular highlights slide across the skin, so the *brightest*
pixels move over time. A flat print or a screen reflects light like a plane: the
highlight structure is static or globally uniform. A rigid mask sits in between.

This is a weak, supporting cue — the pulse coherence and spectral artifact
signals do the heavy lifting — but it adds an independent axis that is expensive
for an attacker to fake simultaneously with the others.

``reflectance_consistency`` returns ``[0, 1]``, higher meaning *more* like a live
3D surface.
"""

from __future__ import annotations

import numpy as np

from .embeddings import _to_gray


def _downsample(gray: np.ndarray, out: int = 12) -> np.ndarray:
    """Area-average downscale to ``out x out`` — smooths away pixel noise so the
    highlight, not sensor grain, drives the centroid."""
    h, w = gray.shape
    rows = np.linspace(0, h, out + 1).astype(int)
    cols = np.linspace(0, w, out + 1).astype(int)
    small = np.empty((out, out), dtype=np.float64)
    for i in range(out):
        r0, r1 = rows[i], max(rows[i + 1], rows[i] + 1)
        for j in range(out):
            c0, c1 = cols[j], max(cols[j + 1], cols[j] + 1)
            small[i, j] = gray[r0:r1, c0:c1].mean()
    return small


def reflectance_consistency(frames: np.ndarray, grid: int = 12) -> float:
    """Score how much the specular highlight *sweeps* over the clip.

    We track the brightness-weighted centroid of each (noise-suppressed) frame and
    measure how far it wanders. A live, curved 3D face shows a highlight that
    slides as the surface normal shifts; a flat print or screen keeps a static
    highlight, so its centroid barely moves.
    """
    frames = np.asarray(frames, dtype=np.float64)
    t = frames.shape[0]
    if t < 2:
        return 0.0

    # Downsample every frame, then subtract the temporal median. This cancels the
    # static identity texture and leaves only what *moves* — the specular
    # highlight for a live face, or just noise for a flat spoof.
    small = np.stack([_downsample(_to_gray(frames[i]), grid) for i in range(t)])
    residual = small - np.median(small, axis=0, keepdims=True)

    centroids = np.empty((t, 2), dtype=np.float64)
    yy, xx = np.mgrid[0:grid, 0:grid].astype(np.float64)
    for i in range(t):
        w = np.clip(residual[i], 0.0, None)  # positive residual = brightening
        if w.sum() <= 1e-9:
            centroids[i] = (grid - 1) / 2.0
            continue
        centroids[i, 0] = (w * yy).sum() / w.sum()
        centroids[i, 1] = (w * xx).sum() / w.sum()

    # Spread (std) of the moving-highlight position over time, grid-normalised.
    spread = float(np.mean(np.std(centroids, axis=0))) / float(grid)
    return float(np.clip(np.tanh(10.0 * spread), 0.0, 1.0))
