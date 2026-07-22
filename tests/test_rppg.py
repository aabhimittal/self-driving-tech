"""Tests for the multi-region rPPG pulse extractor."""

import numpy as np

from facesentry.rppg import (
    HR_BAND_HZ,
    analyze_pulse,
    pulse_coherence,
    pulse_strength,
)
from facesentry.synthetic import generate_sequence


def _sine(bpm, fps, n, phase=0.0):
    t = np.arange(n) / fps
    return 0.5 + 0.02 * np.sin(2 * np.pi * (bpm / 60.0) * t + phase)


def test_pulse_strength_detects_clean_sine():
    fps, n, bpm = 30.0, 150, 72.0
    strength, est_bpm = pulse_strength(_sine(bpm, fps, n), fps)
    assert strength > 0.5
    assert abs(est_bpm - bpm) < 15  # within HR-band bin resolution


def test_pulse_strength_low_on_noise():
    rng = np.random.default_rng(0)
    strength, _ = pulse_strength(0.5 + 0.02 * rng.standard_normal(150), 30.0)
    assert strength < 0.5


def test_coherence_high_for_aligned_regions():
    fps, n = 30.0, 150
    series = {r: _sine(72, fps, n, phase=0.0) for r in ("a", "b", "c")}
    assert pulse_coherence(series, fps) > 0.85


def test_coherence_low_for_disparate_frequencies():
    fps, n = 30.0, 150
    series = {"a": _sine(60, fps, n), "b": _sine(90, fps, n), "c": _sine(120, fps, n)}
    assert pulse_coherence(series, fps) < 0.6


def test_analyze_pulse_separates_genuine_from_attacks():
    genuine = analyze_pulse(generate_sequence("genuine", "alice", seed=1))
    mask = analyze_pulse(generate_sequence("mask", "alice", seed=1))
    deepfake = analyze_pulse(generate_sequence("deepfake", "alice", seed=1))

    g_strength, g_coh, g_bpm = genuine
    # Genuine: strong, coherent pulse in a plausible HR range.
    assert g_strength > 0.6 and g_coh > 0.8
    assert HR_BAND_HZ[0] * 60 <= g_bpm <= HR_BAND_HZ[1] * 60

    # Mask has no pulse; deepfake's pulse is region-incoherent. Either way the
    # physiological evidence (strength * coherence) must be far below genuine.
    assert mask[0] * mask[1] < g_strength * g_coh
    assert deepfake[0] * deepfake[1] < g_strength * g_coh
