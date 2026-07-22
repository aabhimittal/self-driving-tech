"""Tests for the PSCC fusion logic."""

import pytest

from facesentry.fusion import FusionConfig, LivenessFuser
from facesentry.types import LivenessSignals


def _signals(strength, coherence, artifact, refl=0.5, bpm=72.0):
    fuser = LivenessFuser()
    phys = fuser.physiological_evidence(strength, coherence)
    return LivenessSignals(
        pulse_strength=strength,
        pulse_coherence=coherence,
        spectral_artifact=artifact,
        reflectance_consistency=refl,
        cross_consistency=phys * (1.0 - artifact),
        dominant_bpm=bpm,
    )


def test_physiological_evidence_is_soft_and():
    fuser = LivenessFuser()
    # High on both, low if either drops — this is what stops a strong-but-
    # incoherent (deepfake) signal from scoring as live.
    assert fuser.physiological_evidence(1.0, 1.0) == pytest.approx(1.0)
    assert fuser.physiological_evidence(1.0, 0.1) < 0.2
    assert fuser.physiological_evidence(0.1, 1.0) < 0.2


def test_genuine_signals_accepted():
    result = LivenessFuser().fuse(_signals(0.9, 0.95, 0.02))
    assert result.is_live
    assert result.liveness_score > 0.5


def test_absent_pulse_rejected():
    result = LivenessFuser().fuse(_signals(0.2, 0.3, 0.02))
    assert not result.is_live


def test_replay_conflict_rejected():
    # Strong coherent pulse (replay of real video) BUT strong screen artifacts.
    result = LivenessFuser().fuse(_signals(0.8, 1.0, 0.55))
    assert not result.is_live
    assert any("artifact" in r for r in result.reasons)


def test_incoherent_pulse_rejected():
    # Strong per-region signal, but regions disagree (deepfake).
    result = LivenessFuser().fuse(_signals(0.95, 0.3, 0.05))
    assert not result.is_live


def test_reasons_lead_with_concern_when_rejected():
    result = LivenessFuser().fuse(_signals(0.8, 1.0, 0.55))
    assert "artifact" in result.reasons[0]


def test_threshold_is_tunable():
    signals = _signals(0.5, 0.5, 0.1)
    strict = LivenessFuser(FusionConfig(logistic_bias=1.5))
    lax = LivenessFuser(FusionConfig(logistic_bias=-0.5))
    assert lax.fuse(signals).liveness_score > strict.fuse(signals).liveness_score
