"""Tests for the synthetic face-clip generators."""

import numpy as np
import pytest

from facesentry.synthetic import ALL_KINDS, ATTACK_KINDS, generate_sequence
from facesentry.types import FrameSequence


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_generates_valid_frame_sequence(kind):
    clip = generate_sequence(kind, "alice", num_frames=60, size=32)
    assert isinstance(clip, FrameSequence)
    assert clip.frames.shape == (60, 32, 32, 3)
    assert clip.frames.min() >= 0.0 and clip.frames.max() <= 1.0
    assert clip.subject_id == "alice"


def test_generation_is_deterministic():
    a = generate_sequence("genuine", "bob", seed=42)
    b = generate_sequence("genuine", "bob", seed=42)
    assert np.array_equal(a.frames, b.frames)


def test_different_seeds_differ():
    a = generate_sequence("genuine", "bob", seed=1)
    b = generate_sequence("genuine", "bob", seed=2)
    assert not np.array_equal(a.frames, b.frames)


def test_identity_texture_is_kind_independent():
    # The low-frequency identity should be shared between a genuine capture and a
    # spoof of the same person (that is what makes recognition match the spoof).
    genuine = generate_sequence("genuine", "carol", seed=1).mean_frame()
    spoof = generate_sequence("mask", "carol", seed=1).mean_frame()
    # Coarse (low-frequency) structure should be highly correlated.
    g = genuine.reshape(-1)
    s = spoof.reshape(-1)
    corr = np.corrcoef(g, s)[0, 1]
    assert corr > 0.8


def test_unknown_kind_raises():
    with pytest.raises(ValueError):
        generate_sequence("hologram", "alice")


@pytest.mark.parametrize("kind", ATTACK_KINDS)
def test_attacks_preserve_identity_vs_other_subject(kind):
    # A spoof of subject X should look more like genuine X than like genuine Y.
    x_gen = generate_sequence("genuine", "subject_x", seed=1).mean_frame().reshape(-1)
    x_spoof = generate_sequence(kind, "subject_x", seed=3).mean_frame().reshape(-1)
    y_gen = generate_sequence("genuine", "subject_y", seed=1).mean_frame().reshape(-1)
    same = np.corrcoef(x_gen, x_spoof)[0, 1]
    diff = np.corrcoef(x_gen, y_gen)[0, 1]
    assert same > diff
