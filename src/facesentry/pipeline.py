"""End-to-end face verification: recognise the identity *and* prove liveness.

The central idea behind FaceSentry is that recognition alone is not enough — an
attacker holding a photo of an enrolled user will *match*. A trustworthy decision
requires both:

    verified  ==  recognised(identity)  AND  is_live(anti-fraud)

:class:`FaceVerifier` ties the recognition gallery to the liveness detector and
returns a single :class:`VerificationResult` with a combined trust score and a
human-readable decision explaining exactly why a clip was accepted or rejected.
"""

from __future__ import annotations

from typing import Optional

from .embeddings import FaceEmbedder, FaceGallery
from .fusion import FusionConfig
from .liveness import LivenessDetector
from .types import FrameSequence, RecognitionResult, VerificationResult


class FaceVerifier:
    """Recognition + anti-fraud in one object.

    Args:
        recognition_threshold: Minimum cosine similarity to accept an identity.
        fusion_config: Liveness fusion weights/operating point.
        embedder: Optional custom embedder (e.g. a production face model).
    """

    def __init__(
        self,
        recognition_threshold: float = 0.5,
        fusion_config: Optional[FusionConfig] = None,
        embedder: Optional[FaceEmbedder] = None,
    ) -> None:
        self.gallery = FaceGallery(embedder)
        self.liveness = LivenessDetector(fusion_config)
        self.recognition_threshold = recognition_threshold

    # -- enrolment -----------------------------------------------------------
    def enroll(self, subject_id: str, clip: FrameSequence) -> None:
        """Register a subject from a (trusted) enrolment clip."""
        self.gallery.enroll(subject_id, clip)

    # -- verification --------------------------------------------------------
    def verify(self, clip: FrameSequence, claimed_id: Optional[str] = None) -> VerificationResult:
        """Verify a clip.

        If ``claimed_id`` is given, run 1:1 verification against it; otherwise
        run 1:N identification across the gallery. Either way, the clip must also
        pass the liveness check to be accepted.
        """
        liveness = self.liveness.analyze(clip)

        if claimed_id is not None:
            matched, sim = self.gallery.verify(claimed_id, clip, self.recognition_threshold)
            recognition = RecognitionResult(similarity=sim, matched=matched, subject_id=claimed_id)
        else:
            sid, sim = self.gallery.identify(clip, self.recognition_threshold)
            recognition = RecognitionResult(
                similarity=sim, matched=sid is not None, subject_id=sid
            )

        verified = bool(recognition.matched and liveness.is_live)
        # Trust score only means something when the identity is right; gate it on
        # the match so a live stranger cannot accrue trust.
        trust = liveness.liveness_score * max(recognition.similarity, 0.0) if recognition.matched else 0.0

        decision = self._decision_text(recognition, liveness, verified)
        return VerificationResult(
            verified=verified,
            decision=decision,
            trust_score=float(trust),
            liveness=liveness,
            recognition=recognition,
            threshold=self.recognition_threshold,
        )

    @staticmethod
    def _decision_text(recognition, liveness, verified: bool) -> str:
        if verified:
            return f"ACCEPT: {recognition.subject_id} (live)"
        if not recognition.matched:
            return "REJECT: identity not recognised"
        # Recognised but not live — surface the top liveness reason.
        top = liveness.reasons[0] if liveness.reasons else "failed liveness"
        return f"REJECT: {recognition.subject_id} recognised but not live — {top}"
