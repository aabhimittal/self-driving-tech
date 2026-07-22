"""Liveness / presentation-attack detection: signals in, decision out.

:class:`LivenessDetector` orchestrates the anti-fraud stage end to end:

    clip -> rPPG pulse (strength + coherence)
         -> spectral artifact score
         -> reflectance consistency
         -> PSCC fusion -> LivenessResult

It is deliberately thin: each cue lives in its own module so it can be tested,
swapped or upgraded in isolation, and the fusion weights live in
:class:`~facesentry.fusion.FusionConfig`.
"""

from __future__ import annotations

from . import frequency, reflectance, rppg
from .fusion import FusionConfig, LivenessFuser
from .types import FrameSequence, LivenessResult, LivenessSignals


class LivenessDetector:
    """Extract anti-fraud signals from a clip and fuse them into a decision."""

    def __init__(self, config: FusionConfig | None = None) -> None:
        self.fuser = LivenessFuser(config)

    def extract_signals(self, clip: FrameSequence) -> LivenessSignals:
        """Run every cue extractor and return the raw :class:`LivenessSignals`."""
        strength, coherence, bpm = rppg.analyze_pulse(clip)
        artifact = frequency.mean_spectral_artifact(clip.frames)
        refl = reflectance.reflectance_consistency(clip.frames)
        phys = self.fuser.physiological_evidence(strength, coherence)
        return LivenessSignals(
            pulse_strength=strength,
            pulse_coherence=coherence,
            spectral_artifact=artifact,
            reflectance_consistency=refl,
            cross_consistency=phys * (1.0 - artifact),
            dominant_bpm=bpm,
        )

    def analyze(self, clip: FrameSequence) -> LivenessResult:
        """Full anti-fraud pass: extract signals, then fuse into a decision."""
        return self.fuser.fuse(self.extract_signals(clip))
