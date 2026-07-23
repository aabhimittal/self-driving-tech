"""FaceSentry — AI facial recognition with novel anti-fraud detection.

FaceSentry pairs a face-recognition stage with a **Physiological-Spectral
Cross-Consistency (PSCC)** anti-fraud stage that catches presentation and
synthesis attacks (printed photos, replayed video, 3D masks, deepfakes) by
checking that a face carries a real, region-coherent cardiac pulse *and* a
natural, artifact-free spectrum — and that those two axes agree.

Quick start::

    from facesentry import FaceVerifier
    from facesentry.synthetic import generate_sequence

    verifier = FaceVerifier()
    verifier.enroll("alice", generate_sequence("genuine", "alice"))

    live = verifier.verify(generate_sequence("genuine", "alice"))
    spoof = verifier.verify(generate_sequence("replay", "alice"))
    print(live.summary())   # ACCEPT: alice (live) ...
    print(spoof.summary())  # REJECT: alice recognised but not live ...

See ``docs/facesentry/novel-techniques.md`` for the method and ``docs/facesentry/architecture.md`` for
the module layout.
"""

from .alignment import align_face
from .deep_embeddings import OnnxFaceEmbedder
from .detection import (
    FaceBox,
    FaceDetector,
    MTCNNDetector,
    RetinaFaceDetector,
    WholeFrameDetector,
    align_clip,
)
from .embeddings import FaceEmbedder, FaceGallery, cosine_similarity
from .fusion import FusionConfig, LivenessFuser
from .liveness import LivenessDetector
from .pad import PadReport, PadSample, evaluate_pad, synthetic_pad_dataset
from .pipeline import FaceVerifier
from .types import (
    FrameSequence,
    LivenessResult,
    LivenessSignals,
    RecognitionResult,
    VerificationResult,
)

__version__ = "0.1.0"

__all__ = [
    "FaceVerifier",
    "LivenessDetector",
    "LivenessFuser",
    "FusionConfig",
    "FaceEmbedder",
    "OnnxFaceEmbedder",
    "FaceGallery",
    "cosine_similarity",
    "align_face",
    "align_clip",
    "FaceBox",
    "FaceDetector",
    "WholeFrameDetector",
    "MTCNNDetector",
    "RetinaFaceDetector",
    "evaluate_pad",
    "synthetic_pad_dataset",
    "PadSample",
    "PadReport",
    "FrameSequence",
    "LivenessSignals",
    "LivenessResult",
    "RecognitionResult",
    "VerificationResult",
    "__version__",
]
