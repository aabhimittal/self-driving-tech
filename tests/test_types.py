"""Tests for the core data structures."""

import numpy as np
import pytest

from facesentry.types import DEFAULT_REGIONS, FrameSequence


def _frames(t=10, h=32, w=32):
    return np.random.default_rng(0).random((t, h, w, 3))


def test_frame_sequence_properties():
    clip = FrameSequence(_frames(12, 40, 48), fps=25.0, subject_id="x")
    assert clip.num_frames == 12
    assert clip.height == 40 and clip.width == 48
    assert clip.mean_frame().shape == (40, 48, 3)


def test_frames_are_clipped_to_unit_range():
    raw = _frames() * 2.0 - 0.5  # out of [0, 1]
    clip = FrameSequence(raw)
    assert clip.frames.min() >= 0.0 and clip.frames.max() <= 1.0


def test_region_pixels_shape():
    clip = FrameSequence(_frames(8, 50, 50))
    pixels = clip.region_pixels(DEFAULT_REGIONS["forehead"])
    assert pixels.shape[0] == 8 and pixels.shape[2] == 3
    assert pixels.shape[1] > 0


@pytest.mark.parametrize("bad", [
    np.zeros((5, 5, 3)),        # missing time axis
    np.zeros((10, 8, 8, 1)),    # wrong channel count
    np.zeros((1, 8, 8, 3)),     # too few frames
])
def test_invalid_frames_raise(bad):
    with pytest.raises(ValueError):
        FrameSequence(bad)


def test_non_positive_fps_raises():
    with pytest.raises(ValueError):
        FrameSequence(_frames(), fps=0.0)
