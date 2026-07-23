"""Presentation-Attack-Detection (PAD) evaluation: standard metrics + harness.

To claim anything about real-world liveness accuracy you validate on public PAD
datasets (CASIA-FASD, Replay-Attack, OULU-NPU, CelebDF, SiW) using the metrics
from ISO/IEC 30107-3 and the OULU-NPU protocol:

* **APCER** (Attack Presentation Classification Error Rate) — fraction of *attack*
  presentations wrongly accepted as bonafide. Reported **per attack type (PAI)**,
  and the headline APCER is the **worst** (max) over PAI types: a system is only
  as strong as the attack it handles worst.
* **BPCER** (Bonafide Presentation Classification Error Rate) — fraction of
  genuine presentations wrongly rejected.
* **ACER** = (APCER + BPCER) / 2, at a fixed operating threshold.
* **EER** — the threshold where the overall attack-acceptance rate equals the
  bonafide-rejection rate; a threshold-free summary.
* **HTER** = (FAR + FRR) / 2 at a chosen threshold (often the dev-set EER
  threshold applied to the test set).

This module provides the metrics (unit-tested on synthetic scores), a light
dataset abstraction so any real dataset can be plugged in, and a synthetic PAD
set built from FaceSentry's generators so the harness runs end-to-end with no
downloads. See ``docs/facesentry/pad-validation.md`` for wiring in real data.

Convention: a **higher liveness score means more bonafide**. A sample is
predicted bonafide iff ``score >= threshold``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .synthetic import ATTACK_KINDS, generate_sequence
from .types import FrameSequence

BONAFIDE = "bonafide"


@dataclass
class PadSample:
    """One labelled presentation.

    Attributes:
        clip: The face clip.
        is_bonafide: True for a genuine live face, False for any attack.
        pai: Presentation-Attack-Instrument label (e.g. ``"print"``, ``"replay"``)
            for attacks; ``"bonafide"`` for genuine. Drives per-PAI APCER.
    """

    clip: FrameSequence
    is_bonafide: bool
    pai: str = BONAFIDE


def bpcer(bonafide_scores: np.ndarray, threshold: float) -> float:
    """Bonafide rejection rate: fraction of genuine scores below ``threshold``."""
    b = np.asarray(bonafide_scores, dtype=np.float64)
    return float(np.mean(b < threshold)) if b.size else 0.0


def apcer_per_pai(attack_scores: Dict[str, np.ndarray], threshold: float) -> Dict[str, float]:
    """Per-PAI attack acceptance: fraction of each attack type at/above ``threshold``."""
    return {
        pai: (float(np.mean(np.asarray(s) >= threshold)) if len(s) else 0.0)
        for pai, s in attack_scores.items()
    }


def apcer(attack_scores: Dict[str, np.ndarray], threshold: float) -> float:
    """Headline APCER = worst (max) per-PAI acceptance rate."""
    per = apcer_per_pai(attack_scores, threshold)
    return max(per.values()) if per else 0.0


def acer(bonafide_scores: np.ndarray, attack_scores: Dict[str, np.ndarray], threshold: float) -> float:
    """ACER = (APCER + BPCER) / 2 at ``threshold``."""
    return 0.5 * (apcer(attack_scores, threshold) + bpcer(bonafide_scores, threshold))


def far_frr(bonafide_scores: np.ndarray, attack_scores_flat: np.ndarray, threshold: float) -> Tuple[float, float]:
    """False-Accept (attacks passed) and False-Reject (bonafide blocked) rates."""
    a = np.asarray(attack_scores_flat, dtype=np.float64)
    far = float(np.mean(a >= threshold)) if a.size else 0.0
    frr = bpcer(bonafide_scores, threshold)
    return far, frr


def eer(bonafide_scores: np.ndarray, attack_scores_flat: np.ndarray) -> Tuple[float, float]:
    """Equal Error Rate and the threshold achieving it.

    Sweeps every candidate threshold (the unique scores) and returns the point
    where FAR and FRR are closest, with the EER taken as their mean there.
    """
    bona = np.asarray(bonafide_scores, dtype=np.float64)
    atk = np.asarray(attack_scores_flat, dtype=np.float64)
    candidates = np.unique(np.concatenate([bona, atk]))
    # Include a point just above the max so "reject everything" is reachable.
    candidates = np.concatenate([candidates, [candidates.max() + 1e-6]])
    best = (1.0, 0.5)  # (|far-frr|, eer)
    best_thr = candidates[0]
    for thr in candidates:
        far, frr = far_frr(bona, atk, thr)
        gap = abs(far - frr)
        if gap < best[0]:
            best = (gap, 0.5 * (far + frr))
            best_thr = float(thr)
    return best[1], best_thr


def hter(bonafide_scores: np.ndarray, attack_scores_flat: np.ndarray, threshold: float) -> float:
    """Half Total Error Rate = (FAR + FRR) / 2 at ``threshold``."""
    far, frr = far_frr(bonafide_scores, attack_scores_flat, threshold)
    return 0.5 * (far + frr)


@dataclass
class PadReport:
    """Aggregated PAD metrics at a chosen operating threshold."""

    threshold: float
    apcer: float
    bpcer: float
    acer: float
    eer: float
    eer_threshold: float
    hter: float
    apcer_per_pai: Dict[str, float] = field(default_factory=dict)
    n_bonafide: int = 0
    n_attack: int = 0

    def format(self) -> str:
        lines = [
            f"PAD report (operating threshold = {self.threshold:.3f})",
            f"  samples: {self.n_bonafide} bonafide, {self.n_attack} attack",
            f"  APCER (worst PAI): {self.apcer * 100:.2f}%",
            f"  BPCER            : {self.bpcer * 100:.2f}%",
            f"  ACER             : {self.acer * 100:.2f}%",
            f"  EER              : {self.eer * 100:.2f}%  (@ thr {self.eer_threshold:.3f})",
            f"  HTER @ threshold : {self.hter * 100:.2f}%",
            "  APCER by PAI:",
        ]
        for pai, val in sorted(self.apcer_per_pai.items()):
            lines.append(f"    {pai:<10} {val * 100:.2f}%")
        return "\n".join(lines)


def evaluate_pad(
    score_fn: Callable[[FrameSequence], float],
    samples: Sequence[PadSample],
    *,
    threshold: Optional[float] = None,
) -> PadReport:
    """Score a labelled dataset and compute the PAD metrics.

    Args:
        score_fn: Maps a clip to a liveness score in ``[0, 1]`` (higher =
            bonafide). Typically ``lambda c: LivenessDetector().analyze(c).liveness_score``.
        samples: The labelled dataset.
        threshold: Operating threshold for APCER/BPCER/ACER/HTER. If ``None``, the
            EER threshold is used (a common protocol when no dev split is given).

    Returns:
        A :class:`PadReport`.
    """
    bonafide_scores: List[float] = []
    attack_scores: Dict[str, List[float]] = {}
    for s in samples:
        val = float(score_fn(s.clip))
        if s.is_bonafide:
            bonafide_scores.append(val)
        else:
            attack_scores.setdefault(s.pai, []).append(val)

    bona = np.asarray(bonafide_scores, dtype=np.float64)
    attacks = {k: np.asarray(v, dtype=np.float64) for k, v in attack_scores.items()}
    flat = np.concatenate(list(attacks.values())) if attacks else np.asarray([])

    eer_val, eer_thr = eer(bona, flat) if bona.size and flat.size else (0.0, 0.5)
    thr = eer_thr if threshold is None else threshold

    return PadReport(
        threshold=float(thr),
        apcer=apcer(attacks, thr),
        bpcer=bpcer(bona, thr),
        acer=acer(bona, attacks, thr),
        eer=eer_val,
        eer_threshold=eer_thr,
        hter=hter(bona, flat, thr) if bona.size and flat.size else 0.0,
        apcer_per_pai=apcer_per_pai(attacks, thr),
        n_bonafide=int(bona.size),
        n_attack=int(flat.size),
    )


def synthetic_pad_dataset(
    n_subjects: int = 10,
    seeds_per_kind: int = 2,
    *,
    size: int = 64,
) -> List[PadSample]:
    """Build a labelled PAD set from the bundled generators (no downloads).

    Genuine clips are bonafide; each attack family contributes labelled attack
    samples with its kind as the PAI. Handy for exercising the harness and as a
    regression guard; it is **not** a substitute for real-data validation.
    """
    subjects = [f"user_{i:02d}" for i in range(n_subjects)]
    samples: List[PadSample] = []
    for s in subjects:
        for seed in range(seeds_per_kind):
            samples.append(
                PadSample(generate_sequence("genuine", s, seed=seed * 13 + 1, size=size),
                          is_bonafide=True, pai=BONAFIDE)
            )
            for kind in ATTACK_KINDS:
                samples.append(
                    PadSample(generate_sequence(kind, s, seed=seed * 13 + 1, size=size),
                              is_bonafide=False, pai=kind)
                )
    return samples
