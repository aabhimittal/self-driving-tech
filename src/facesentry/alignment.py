"""Face alignment: warp a detected face onto a canonical 5-point template.

Recognition backbones (ArcFace, FaceNet) are trained on **aligned** crops — the
eyes, nose and mouth sit at fixed pixel locations. Feeding an un-aligned face
wrecks accuracy, so a real front-end must detect 5 facial landmarks and warp the
face onto the canonical template before embedding. This module is the alignment
half (detection lives in ``detection.py``); it is pure numpy, so it needs no
OpenCV and is fully testable.

The pipeline is the standard one:

    landmarks (5x2) ── Umeyama similarity transform ──▶ 2x3 affine ── warp ──▶ aligned crop

Alignment also matters for the **anti-fraud** stage: the rPPG regions in
``DEFAULT_REGIONS`` are fractional boxes that only land on the forehead/cheeks if
the face is canonically placed. So the same aligned clip feeds both recognition
and liveness.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np

# Canonical ArcFace 5-point template (left eye, right eye, nose, left mouth,
# right mouth) for a 112x112 crop. This is the de-facto standard used by
# insightface/ArcFace; scale it for other output sizes.
ARCFACE_TEMPLATE_112 = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float64,
)


def reference_landmarks(output_size: int = 112) -> np.ndarray:
    """The canonical 5-point template scaled to a square ``output_size`` crop."""
    return ARCFACE_TEMPLATE_112 * (output_size / 112.0)


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Least-squares similarity transform (rotation+scale+translation) src→dst.

    Implements the Umeyama (1991) estimator without reflection. Returns a ``2x3``
    affine matrix ``M`` such that ``dst ≈ M @ [src; 1]``.
    """
    src = np.asarray(src, dtype=np.float64)
    dst = np.asarray(dst, dtype=np.float64)
    n, dim = src.shape
    src_mean = src.mean(axis=0)
    dst_mean = dst.mean(axis=0)
    src_demean = src - src_mean
    dst_demean = dst - dst_mean

    cov = (dst_demean.T @ src_demean) / n
    U, S, Vt = np.linalg.svd(cov)
    d = np.ones(dim)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        d[-1] = -1  # guard against a reflection
    R = U @ np.diag(d) @ Vt

    var_src = src_demean.var(axis=0).sum()
    scale = 1.0 if var_src < 1e-12 else (S * d).sum() / var_src
    t = dst_mean - scale * (R @ src_mean)

    M = np.zeros((2, 3), dtype=np.float64)
    M[:2, :2] = scale * R
    M[:, 2] = t
    return M


def _invert_affine(M: np.ndarray) -> np.ndarray:
    """Invert a ``2x3`` affine transform."""
    A = np.vstack([M, [0.0, 0.0, 1.0]])
    return np.linalg.inv(A)[:2, :]


def warp_affine(image: np.ndarray, M: np.ndarray, output_hw: Tuple[int, int]) -> np.ndarray:
    """Bilinearly warp ``image`` by the forward affine ``M`` (src→dst), numpy-only.

    Args:
        image: ``(H, W, 3)`` float image.
        M: ``2x3`` forward transform mapping source → output coordinates.
        output_hw: ``(H_out, W_out)`` of the result.

    Out-of-bounds samples are zero (black), matching typical crop behaviour.
    """
    image = np.asarray(image, dtype=np.float64)
    h_out, w_out = output_hw
    m_inv = _invert_affine(M)  # output → source

    ys, xs = np.mgrid[0:h_out, 0:w_out]
    ones = np.ones_like(xs, dtype=np.float64)
    out_coords = np.stack([xs.ravel(), ys.ravel(), ones.ravel()], axis=0)  # (3, N)
    src = m_inv @ out_coords  # (2, N)
    sx, sy = src[0], src[1]

    H, W = image.shape[:2]
    x0 = np.floor(sx).astype(int)
    y0 = np.floor(sy).astype(int)
    x1, y1 = x0 + 1, y0 + 1
    wx, wy = sx - x0, sy - y0

    def sample(xi, yi):
        valid = (xi >= 0) & (xi < W) & (yi >= 0) & (yi < H)
        xi_c = np.clip(xi, 0, W - 1)
        yi_c = np.clip(yi, 0, H - 1)
        vals = image[yi_c, xi_c]  # (N, 3)
        return vals * valid[:, None]

    top = sample(x0, y0) * (1 - wx)[:, None] + sample(x1, y0) * wx[:, None]
    bot = sample(x0, y1) * (1 - wx)[:, None] + sample(x1, y1) * wx[:, None]
    out = top * (1 - wy)[:, None] + bot * wy[:, None]
    return out.reshape(h_out, w_out, 3)


def align_face(image: np.ndarray, landmarks: np.ndarray, output_size: int = 112) -> np.ndarray:
    """Align a face crop from ``image`` given its 5 landmarks.

    Args:
        image: ``(H, W, 3)`` float image containing the face.
        landmarks: ``(5, 2)`` array of (x, y) points in image pixels, ordered
            left-eye, right-eye, nose, left-mouth, right-mouth.
        output_size: Side length of the square aligned crop (112 for ArcFace,
            160 for FaceNet).

    Returns:
        The aligned ``(output_size, output_size, 3)`` crop.
    """
    landmarks = np.asarray(landmarks, dtype=np.float64)
    if landmarks.shape != (5, 2):
        raise ValueError(f"expected 5x2 landmarks, got {landmarks.shape}")
    M = similarity_transform(landmarks, reference_landmarks(output_size))
    return warp_affine(image, M, (output_size, output_size))
