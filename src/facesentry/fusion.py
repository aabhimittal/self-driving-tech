"""Physiological-Spectral Cross-Consistency (PSCC) fusion — the novel core.

Most liveness systems score each cue independently and threshold the average.
PSCC's insight is that the *agreement between cues* carries information the cues
miss on their own. Specifically:

* A genuine face shows a strong, region-coherent pulse **and** a clean spectrum.
  These two facts are physically linked: living skin both pulses and reflects
  light like real tissue.
* The most dangerous attack — a high-quality replay or a deepfake with an
  injected fake pulse — can fake *one* axis. But faking a coherent multi-region
  pulse while *also* keeping a screen-free, artifact-free spectrum is hard. When
  we see a "pulse" sitting next to strong screen/print artifacts, that conflict
  is itself strong evidence of an attack.

PSCC therefore adds two interaction terms on top of the raw cues:

* ``cross_consistency = physiological_evidence * (1 - spectral_artifact)`` —
  rewards the two axes agreeing that the face is live.
* ``conflict = min(physiological_evidence, spectral_artifact)`` — penalises a
  pulse and spoof-artifacts co-occurring, which no genuine capture produces.

The terms are combined into a raw score and squashed through a logistic to a
calibrated ``[0, 1]`` liveness score. All weights live in :class:`FusionConfig`
so the operating point can be tuned per deployment without touching the physics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from .types import LivenessResult, LivenessSignals


def _sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))


@dataclass
class FusionConfig:
    """Weights and calibration for PSCC fusion.

    The defaults are calibrated on the bundled synthetic generators so a genuine
    clip scores well above ``decision_threshold`` and every attack family scores
    well below it. Retune ``logistic_gain``/``logistic_bias`` against your own
    labelled data to move the operating point.
    """

    w_physiological: float = 1.0   # trust in the raw pulse evidence
    w_cross: float = 1.1           # trust in the novel agreement term
    w_reflectance: float = 0.20    # weak supporting 3D-surface cue
    w_artifact: float = 1.2        # penalty for screen/print spectral energy
    w_conflict: float = 0.9        # penalty for pulse+artifact co-occurrence

    # Physiological evidence is a *soft AND* of strength and coherence: a genuine
    # pulse must be both clearly present AND agree across face regions. Using a
    # product (rather than a weighted sum) means a strong-but-incoherent signal —
    # the tell-tale of a deepfake or an injected fake pulse — cannot score high.
    strength_exponent: float = 1.0
    coherence_exponent: float = 1.0

    logistic_gain: float = 5.0
    logistic_bias: float = 0.80
    decision_threshold: float = 0.5


class LivenessFuser:
    """Combine extracted signals into a calibrated liveness decision."""

    def __init__(self, config: FusionConfig | None = None) -> None:
        self.config = config or FusionConfig()

    def physiological_evidence(self, pulse_strength: float, pulse_coherence: float) -> float:
        """Soft-AND of pulse strength and cross-region coherence, in ``[0, 1]``.

        A live pulse must be *both* strong and coherent, so we multiply the two
        (each raised to a tunable exponent). This is what stops a strong but
        physically-inconsistent signal — a deepfake's per-region flicker, or an
        attacker's injected fake pulse — from being mistaken for a heartbeat.
        """
        c = self.config
        s = max(pulse_strength, 0.0) ** c.strength_exponent
        k = max(pulse_coherence, 0.0) ** c.coherence_exponent
        return float(np.clip(s * k, 0.0, 1.0))

    def fuse(self, signals: LivenessSignals) -> LivenessResult:
        """Return a :class:`LivenessResult` with a score and human-readable reasons."""
        c = self.config
        phys = self.physiological_evidence(signals.pulse_strength, signals.pulse_coherence)
        artifact = signals.spectral_artifact
        cross = phys * (1.0 - artifact)
        conflict = min(phys, artifact)

        raw = (
            c.w_physiological * phys
            + c.w_cross * cross
            + c.w_reflectance * signals.reflectance_consistency
            - c.w_artifact * artifact
            - c.w_conflict * conflict
        )
        score = _sigmoid(c.logistic_gain * (raw - c.logistic_bias))
        is_live = score >= c.decision_threshold

        return LivenessResult(
            is_live=is_live,
            liveness_score=score,
            signals=signals,
            reasons=self._explain(signals, phys, cross, conflict, is_live),
        )

    def _explain(
        self,
        s: LivenessSignals,
        phys: float,
        cross: float,
        conflict: float,
        is_live: bool,
    ) -> List[str]:
        """Produce a short rationale, incriminating findings first.

        For a rejected clip the caller surfaces ``reasons[0]``, so the concerns
        that actually drove the rejection must lead; the positive observations
        come last (and are all that remain for a genuine accept).
        """
        concerns: List[str] = []
        positives: List[str] = []

        if s.spectral_artifact >= 0.4:
            concerns.append(f"screen/print spectral artifacts (score {s.spectral_artifact:.2f})")
        if conflict >= 0.25:
            concerns.append("conflict: pulse-like signal co-occurs with spoof artifacts (replay?)")
        if s.pulse_strength < 0.4:
            concerns.append("weak/absent pulse — no clear heart-rate peak")
        if s.pulse_coherence < 0.6:
            concerns.append("region-incoherent pulse — heart rate/phase disagree across face")
        if s.reflectance_consistency < 0.3:
            concerns.append("flat reflectance — surface behaves like paper/screen, not 3D skin")

        if s.pulse_strength >= 0.4 and s.pulse_coherence >= 0.6:
            positives.append(
                f"coherent cardiac pulse across face regions (~{s.dominant_bpm:.0f} bpm)"
            )
        if s.spectral_artifact < 0.2:
            positives.append("clean spectrum — no screen/print artifacts")

        reasons = concerns + positives
        if not reasons:
            reasons.append(
                "all liveness cues consistent with a live face"
                if is_live
                else "liveness below threshold"
            )
        return reasons
