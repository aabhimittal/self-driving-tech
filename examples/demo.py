"""End-to-end FaceSentry walkthrough.

Run with:  python examples/demo.py

Enrols one subject from a genuine clip, then verifies a fresh genuine clip plus
one of every attack family, printing the per-cue signals and the accept/reject
decision with reasons. Everything is synthetic, so no camera or dataset is needed.
"""

from __future__ import annotations

from facesentry import FaceVerifier
from facesentry.synthetic import ATTACK_KINDS, generate_sequence


def main() -> None:
    subject = "alice"
    verifier = FaceVerifier()

    # Enrolment: a trusted, genuine capture of the subject.
    verifier.enroll(subject, generate_sequence("genuine", subject, seed=1))
    print(f"Enrolled '{subject}'.\n")

    for kind in ["genuine"] + ATTACK_KINDS:
        clip = generate_sequence(kind, subject, seed=42)
        result = verifier.verify(clip, claimed_id=subject)
        sig = result.liveness.signals

        print(f"[{kind}]  {result.decision}")
        print(f"    trust={result.trust_score:.2f}  liveness={result.liveness.liveness_score:.2f}"
              f"  id_sim={result.recognition.similarity:.2f}")
        print(f"    pulse_strength={sig.pulse_strength:.2f}  coherence={sig.pulse_coherence:.2f}"
              f"  artifact={sig.spectral_artifact:.2f}  reflectance={sig.reflectance_consistency:.2f}")
        for reason in result.liveness.reasons:
            print(f"      - {reason}")
        print()


if __name__ == "__main__":
    main()
