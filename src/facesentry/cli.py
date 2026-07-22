"""Command-line interface for FaceSentry.

Subcommands:

* ``facesentry demo`` — enrol a subject from a genuine clip, then verify a fresh
  genuine clip plus one of every attack family, printing the per-cue signals and
  the accept/reject decision. This runs entirely on synthetic data, so it works
  with no camera, dataset or model.
* ``facesentry signals --kind replay`` — print the raw liveness signals for a
  single generated clip (handy for calibration).
"""

from __future__ import annotations

import argparse
from typing import List

from .fusion import FusionConfig
from .liveness import LivenessDetector
from .pipeline import FaceVerifier
from .synthetic import ALL_KINDS, ATTACK_KINDS, generate_sequence


def _fmt_signals(sig) -> str:
    return (
        f"pulse_str={sig.pulse_strength:.2f} coh={sig.pulse_coherence:.2f} "
        f"artifact={sig.spectral_artifact:.2f} refl={sig.reflectance_consistency:.2f} "
        f"cross={sig.cross_consistency:.2f} bpm={sig.dominant_bpm:.0f}"
    )


def _cmd_demo(args: argparse.Namespace) -> int:
    subject = args.subject
    verifier = FaceVerifier()
    verifier.enroll(subject, generate_sequence("genuine", subject, seed=1))

    print(f"Enrolled subject '{subject}'. Verifying presentations:\n")
    header = f"{'presentation':<12} {'decision':<48} {'trust':>6} {'live':>6}"
    print(header)
    print("-" * len(header))

    correct = 0
    total = 0
    order: List[str] = ["genuine"] + ATTACK_KINDS
    for kind in order:
        clip = generate_sequence(kind, subject, seed=100 + order.index(kind))
        result = verifier.verify(clip, claimed_id=subject)
        expected_accept = kind == "genuine"
        ok = result.verified == expected_accept
        correct += int(ok)
        total += 1
        flag = "OK " if ok else "!! "
        print(
            f"{flag}{kind:<9} {result.decision:<48} "
            f"{result.trust_score:>6.2f} {result.liveness.liveness_score:>6.2f}"
        )
        if args.verbose:
            print(f"      signals: {_fmt_signals(result.liveness.signals)}")
            for reason in result.liveness.reasons:
                print(f"        - {reason}")

    print(f"\nCorrect decisions: {correct}/{total}")
    return 0 if correct == total else 1


def _cmd_signals(args: argparse.Namespace) -> int:
    detector = LivenessDetector(FusionConfig())
    clip = generate_sequence(args.kind, args.subject, seed=args.seed)
    result = detector.analyze(clip)
    print(f"kind={args.kind} subject={args.subject}")
    print(f"  {_fmt_signals(result.signals)}")
    print(f"  liveness_score={result.liveness_score:.3f} is_live={result.is_live}")
    for reason in result.reasons:
        print(f"    - {reason}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="facesentry",
        description="Facial recognition with physiological-spectral anti-fraud detection.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    demo = sub.add_parser("demo", help="run the end-to-end synthetic demo")
    demo.add_argument("--subject", default="alice", help="subject id to enrol")
    demo.add_argument("-v", "--verbose", action="store_true", help="print per-cue signals")
    demo.set_defaults(func=_cmd_demo)

    sig = sub.add_parser("signals", help="print raw liveness signals for one clip")
    sig.add_argument("--kind", choices=ALL_KINDS, default="genuine")
    sig.add_argument("--subject", default="alice")
    sig.add_argument("--seed", type=int, default=7)
    sig.set_defaults(func=_cmd_signals)

    return parser


def main(argv: List[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
