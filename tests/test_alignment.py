"""Tests for face alignment (Umeyama similarity transform + numpy warp)."""

import numpy as np
import pytest

from facesentry.alignment import (
    align_face,
    reference_landmarks,
    similarity_transform,
    warp_affine,
)


def test_similarity_transform_recovers_known_transform():
    rng = np.random.default_rng(0)
    src = rng.uniform(0, 100, (5, 2))
    theta, scale, t = 0.3, 1.7, np.array([5.0, -3.0])
    R = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    dst = scale * (R @ src.T).T + t
    M = similarity_transform(src, dst)
    pred = (M[:, :2] @ src.T).T + M[:, 2]
    assert np.allclose(pred, dst, atol=1e-8)


def test_warp_affine_identity_preserves_image():
    rng = np.random.default_rng(1)
    img = rng.uniform(0, 1, (40, 40, 3))
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    out = warp_affine(img, identity, (40, 40))
    assert np.allclose(out, img, atol=1e-9)


def test_warp_affine_translation_shifts_content():
    img = np.zeros((20, 20, 3))
    img[5, 5] = 1.0
    shift = np.array([[1.0, 0.0, 3.0], [0.0, 1.0, 2.0]])  # src->dst: +3x, +2y
    out = warp_affine(img, shift, (20, 20))
    assert out[7, 8, 0] == pytest.approx(1.0, abs=1e-6)  # (5,5) -> (8,7)


def test_align_face_maps_landmarks_onto_template():
    rng = np.random.default_rng(2)
    img = rng.uniform(0, 1, (120, 120, 3))
    lm = np.array([[30, 40], [80, 42], [55, 70], [35, 95], [78, 96]], dtype=float)
    aligned = align_face(img, lm, output_size=112)
    assert aligned.shape == (112, 112, 3)
    # The fitted transform should map the landmarks close to the template
    # (residual is bounded by the similarity model's 4 DOF over 5 points).
    M = similarity_transform(lm, reference_landmarks(112))
    mapped = (M[:, :2] @ lm.T).T + M[:, 2]
    assert np.linalg.norm(mapped - reference_landmarks(112), axis=1).max() < 5.0


def test_align_face_rejects_bad_landmark_shape():
    with pytest.raises(ValueError):
        align_face(np.zeros((50, 50, 3)), np.zeros((3, 2)))
