#!/usr/bin/env python3
"""Quantitative evaluation of FaceSentry on the synthetic generators.

Run from the repo root (the script adds ``src/`` to ``sys.path`` itself):

    python .claude/skills/facial-antifraud/scripts/evaluate.py [--subjects N] [--seeds N]

Reports the three numbers that matter when tuning the detector:

  * end-to-end verification accuracy (genuine accepted, attacks rejected),
  * the genuine-vs-attack liveness-score margin,
  * recognition match / impostor separation.

Healthy targets: 100% end-to-end, liveness margin > 0.4, impostor similarity
< 0.5 with same-subject match > 0.9. Use it after any change to a signal
extractor, the fusion, or the synthetic generators to confirm separation held.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Locate the repo root by walking up until we find src/facesentry.
_here = Path(__file__).resolve()
for _root in _here.parents:
    if (_root / "src" / "facesentry").is_dir():
        sys.path.insert(0, str(_root / "src"))
        break
else:  # pragma: no cover
    sys.exit("Could not locate src/facesentry — run from within the repo.")

import numpy as np  # noqa: E402

from facesentry import FaceVerifier  # noqa: E402
from facesentry.embeddings import FaceGallery, cosine_similarity  # noqa: E402
from facesentry.liveness import LivenessDetector  # noqa: E402
from facesentry.synthetic import ATTACK_KINDS, generate_sequence  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--subjects", type=int, default=12, help="number of identities")
    ap.add_argument("--seeds", type=int, default=3, help="clips per (subject, kind)")
    args = ap.parse_args()

    subjects = [f"user_{i:02d}" for i in range(args.subjects)]
    kinds = ["genuine"] + ATTACK_KINDS
    seeds = [s * 17 + 3 for s in range(args.seeds)]

    det = LivenessDetector()

    # --- Liveness separation + per-kind end-to-end accuracy --------------------
    live_scores = {k: [] for k in kinds}
    correct = total = false_accept = false_reject = 0
    per_kind = {k: [0, 0] for k in kinds}

    for s in subjects:
        verifier = FaceVerifier()
        verifier.enroll(s, generate_sequence("genuine", s, seed=1))
        for kind in kinds:
            for seed in seeds:
                clip = generate_sequence(kind, s, seed=seed)
                live_scores[kind].append(det.analyze(clip).liveness_score)
                res = verifier.verify(clip, claimed_id=s)
                expect = kind == "genuine"
                ok = res.verified == expect
                correct += ok
                total += 1
                per_kind[kind][0] += ok
                per_kind[kind][1] += 1
                false_accept += res.verified and not expect
                false_reject += (not res.verified) and expect

    # --- Recognition match / impostor separation -------------------------------
    gallery = FaceGallery()
    for s in subjects:
        gallery.enroll(s, generate_sequence("genuine", s, seed=1))
    match, impostor = [], []
    for s in subjects:
        for kind in kinds:
            match.append(
                cosine_similarity(
                    gallery.embedder.embed(generate_sequence(kind, s, seed=5)),
                    gallery._embeddings[s],
                )
            )
        for other in subjects:
            if other != s:
                impostor.append(
                    cosine_similarity(
                        gallery.embedder.embed(generate_sequence("genuine", other, seed=2)),
                        gallery._embeddings[s],
                    )
                )

    # --- Report ----------------------------------------------------------------
    g = np.array(live_scores["genuine"])
    atk = np.concatenate([np.array(live_scores[k]) for k in ATTACK_KINDS])
    margin = g.min() - atk.max()

    print(f"Subjects={args.subjects}  seeds/kind={args.seeds}\n")
    print("Liveness score by presentation (mean / min / max):")
    for kind in kinds:
        a = np.array(live_scores[kind])
        print(f"  {kind:<9} {a.mean():.3f} / {a.min():.3f} / {a.max():.3f}"
              f"   verify {per_kind[kind][0]}/{per_kind[kind][1]}")
    print(f"\nGenuine-vs-attack liveness margin: {margin:+.3f}  (want > 0.4)")
    print(f"End-to-end verification: {correct}/{total} = {correct/total:.3f}"
          f"  (false-accepts={false_accept}, false-rejects={false_reject})")
    print(f"Recognition: match min={min(match):.3f}  impostor max={max(impostor):.3f}"
          f"  gap={min(match) - max(impostor):+.3f}  (want gap > 0)")

    healthy = (
        correct == total
        and margin > 0.4
        and min(match) > 0.9
        and max(impostor) < 0.5
    )
    print("\n" + ("PASS: separation is healthy." if healthy else "WARN: check regressions above."))
    return 0 if healthy else 1


if __name__ == "__main__":
    raise SystemExit(main())
