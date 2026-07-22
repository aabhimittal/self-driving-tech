"""Tests for the spectral (print/screen) artifact detector."""

import numpy as np

from facesentry.frequency import mean_spectral_artifact, spectral_artifact_score
from facesentry.synthetic import generate_sequence


def _smooth_image(size=48):
    yy, xx = np.mgrid[0:size, 0:size] / size
    return 0.5 + 0.2 * np.sin(2 * np.pi * (xx + yy))  # low-frequency only


def _moire_image(size=48, freq=0.30):
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    grid = np.sin(2 * np.pi * freq * xx) * np.sin(2 * np.pi * freq * yy)
    return np.clip(0.5 + 0.25 * grid, 0.0, 1.0)


def test_score_in_unit_interval():
    for img in (_smooth_image(), _moire_image()):
        s = spectral_artifact_score(img)
        assert 0.0 <= s <= 1.0


def test_moire_scores_higher_than_smooth():
    assert spectral_artifact_score(_moire_image()) > spectral_artifact_score(_smooth_image()) + 0.3


def test_accepts_colour_and_gray():
    gray = _moire_image()
    colour = np.stack([gray] * 3, axis=-1)
    assert spectral_artifact_score(colour) > 0.3


def test_genuine_clip_has_low_artifact_replay_high():
    genuine = mean_spectral_artifact(generate_sequence("genuine", "alice", seed=1).frames)
    replay = mean_spectral_artifact(generate_sequence("replay", "alice", seed=1).frames)
    assert genuine < 0.2
    assert replay > genuine + 0.2
