"""End-to-end verification tests (recognition + anti-fraud)."""

import pytest

from facesentry import FaceVerifier
from facesentry.liveness import LivenessDetector
from facesentry.synthetic import ATTACK_KINDS, generate_sequence


def test_genuine_is_accepted():
    verifier = FaceVerifier()
    verifier.enroll("alice", generate_sequence("genuine", "alice", seed=1))
    result = verifier.verify(generate_sequence("genuine", "alice", seed=9), claimed_id="alice")
    assert result.verified
    assert result.decision.startswith("ACCEPT")
    assert result.trust_score > 0.5


@pytest.mark.parametrize("attack", ATTACK_KINDS)
def test_attacks_are_rejected(attack):
    verifier = FaceVerifier()
    verifier.enroll("alice", generate_sequence("genuine", "alice", seed=1))
    result = verifier.verify(generate_sequence(attack, "alice", seed=9), claimed_id="alice")
    assert not result.verified
    # Rejected for liveness, not for recognition — the spoof still matches alice.
    assert result.recognition.matched
    assert "not live" in result.decision


def test_impostor_rejected_even_if_live():
    verifier = FaceVerifier()
    verifier.enroll("alice", generate_sequence("genuine", "alice", seed=1))
    verifier.enroll("bob", generate_sequence("genuine", "bob", seed=1))
    # A live capture of bob, but claiming to be alice.
    result = verifier.verify(generate_sequence("genuine", "bob", seed=9), claimed_id="alice")
    assert not result.verified
    assert not result.recognition.matched
    assert result.trust_score == 0.0


def test_identification_mode_accepts_genuine():
    verifier = FaceVerifier()
    for s in ("alice", "bob", "carol"):
        verifier.enroll(s, generate_sequence("genuine", s, seed=1))
    result = verifier.verify(generate_sequence("genuine", "carol", seed=9))  # no claimed_id
    assert result.verified
    assert result.recognition.subject_id == "carol"


def test_full_matrix_accuracy():
    # A compact accuracy check across several subjects and every attack family.
    subjects = [f"user_{i}" for i in range(4)]
    correct = total = 0
    for s in subjects:
        verifier = FaceVerifier()
        verifier.enroll(s, generate_sequence("genuine", s, seed=1))
        for kind in ["genuine"] + ATTACK_KINDS:
            for seed in (5, 11):
                res = verifier.verify(generate_sequence(kind, s, seed=seed), claimed_id=s)
                correct += int(res.verified == (kind == "genuine"))
                total += 1
    assert correct == total, f"only {correct}/{total} correct"


def test_liveness_detector_signals_shape():
    detector = LivenessDetector()
    signals = detector.extract_signals(generate_sequence("genuine", "alice", seed=1))
    for value in signals.as_dict().values():
        assert isinstance(value, float)
    assert 0.0 <= signals.pulse_coherence <= 1.0
