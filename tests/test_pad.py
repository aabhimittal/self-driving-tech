"""Tests for the PAD evaluation harness and ISO/IEC 30107-3 metrics."""

import numpy as np
import pytest

from facesentry.liveness import LivenessDetector
from facesentry.pad import (
    acer,
    apcer,
    apcer_per_pai,
    bpcer,
    eer,
    evaluate_pad,
    far_frr,
    hter,
    synthetic_pad_dataset,
)


def test_bpcer_counts_rejected_bonafide():
    bona = np.array([0.9, 0.4, 0.8, 0.3])  # two below 0.5
    assert bpcer(bona, 0.5) == pytest.approx(0.5)


def test_apcer_is_worst_case_over_pai():
    attacks = {"print": np.array([0.1, 0.2]), "replay": np.array([0.6, 0.7, 0.1])}
    per = apcer_per_pai(attacks, 0.5)
    assert per["print"] == pytest.approx(0.0)
    assert per["replay"] == pytest.approx(2 / 3)
    assert apcer(attacks, 0.5) == pytest.approx(2 / 3)  # worst PAI


def test_acer_is_mean_of_apcer_bpcer():
    bona = np.array([0.9, 0.4])           # bpcer@.5 = 0.5
    attacks = {"replay": np.array([0.6])}  # apcer@.5 = 1.0
    assert acer(bona, attacks, 0.5) == pytest.approx(0.75)


def test_far_frr_directions():
    bona = np.array([0.9, 0.8])
    attacks = np.array([0.1, 0.6])
    far, frr = far_frr(bona, attacks, 0.5)
    assert far == pytest.approx(0.5)  # one attack (0.6) accepted
    assert frr == pytest.approx(0.0)  # no bonafide rejected


def test_eer_zero_for_perfect_separation():
    e, thr = eer(np.array([0.9, 0.8, 0.95]), np.array([0.1, 0.2, 0.05]))
    assert e == pytest.approx(0.0)
    assert 0.2 <= thr <= 0.9


def test_eer_half_for_identical_distributions():
    scores = np.array([0.4, 0.5, 0.6])
    e, _ = eer(scores.copy(), scores.copy())
    assert e == pytest.approx(0.5, abs=0.2)


def test_hter_matches_manual():
    bona = np.array([0.9, 0.2])         # frr@.5 = 0.5
    attacks = np.array([0.1, 0.8])      # far@.5 = 0.5
    assert hter(bona, attacks, 0.5) == pytest.approx(0.5)


def test_evaluate_pad_on_synthetic_is_strong():
    detector = LivenessDetector()
    dataset = synthetic_pad_dataset(n_subjects=6, seeds_per_kind=1)
    report = evaluate_pad(lambda c: detector.analyze(c).liveness_score, dataset)
    # Synthetic set is cleanly separable, so the harness should report near-zero
    # error and cover every attack family.
    assert report.n_bonafide == 6
    assert report.n_attack == 6 * 4
    assert report.acer < 0.05
    assert set(report.apcer_per_pai) == {"print", "replay", "mask", "deepfake"}


def test_evaluate_pad_report_formats():
    detector = LivenessDetector()
    dataset = synthetic_pad_dataset(n_subjects=3, seeds_per_kind=1)
    text = evaluate_pad(lambda c: detector.analyze(c).liveness_score, dataset).format()
    assert "APCER" in text and "BPCER" in text and "EER" in text
