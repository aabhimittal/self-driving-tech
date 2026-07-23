"""Presentation-Attack-Detection benchmark on FaceSentry's synthetic dataset.

    python examples/pad_benchmark.py

Runs the FaceSentry liveness scorer over a labelled synthetic PAD set and reports
the ISO/IEC 30107-3 metrics (APCER / BPCER / ACER / EER / HTER) at both the EER
threshold and the pipeline's deployed operating threshold (0.5).

This exercises the *harness*; the synthetic generators are cleanly separable, so
the numbers here are near-perfect and reflect the sandbox, **not** field
accuracy. To benchmark for real, point the same `evaluate_pad` call at a public
dataset — see `docs/facesentry/pad-validation.md`.
"""

from __future__ import annotations

from facesentry.liveness import LivenessDetector
from facesentry.pad import evaluate_pad, synthetic_pad_dataset


def main() -> None:
    detector = LivenessDetector()
    score = lambda clip: detector.analyze(clip).liveness_score  # noqa: E731

    dataset = synthetic_pad_dataset(n_subjects=10, seeds_per_kind=2)
    print(f"Synthetic PAD set: {len(dataset)} presentations "
          f"({sum(s.is_bonafide for s in dataset)} bonafide)\n")

    print("== At the EER threshold ==")
    print(evaluate_pad(score, dataset).format())

    print("\n== At the deployed operating threshold (0.5) ==")
    print(evaluate_pad(score, dataset, threshold=0.5).format())


if __name__ == "__main__":
    main()
