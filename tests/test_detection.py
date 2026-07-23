"""Tests for the detection front-end and detect->align->clip preprocessor."""

import numpy as np
import pytest

from facesentry import FaceVerifier
from facesentry.alignment import reference_landmarks
from facesentry.detection import (
    FaceBox,
    MTCNNDetector,
    WholeFrameDetector,
    align_clip,
)
from facesentry.synthetic import ATTACK_KINDS, generate_sequence


def test_whole_frame_detector_returns_full_frame_box():
    img = np.zeros((64, 80, 3))
    boxes = WholeFrameDetector().detect(img)
    assert len(boxes) == 1
    assert np.allclose(boxes[0].bbox, [0, 0, 80, 64])
    assert boxes[0].landmarks.shape == (5, 2)


def test_align_clip_shape_and_metadata():
    clip = generate_sequence("genuine", "alice", seed=1, size=112)
    aligned = align_clip(clip, WholeFrameDetector(), output_size=112)
    assert aligned.frames.shape == (clip.num_frames, 112, 112, 3)
    assert aligned.fps == clip.fps
    assert aligned.subject_id == "alice"


def test_align_clip_raises_when_no_face():
    class EmptyDetector:
        def detect(self, image):
            return []

    with pytest.raises(ValueError):
        align_clip(generate_sequence("genuine", "alice", size=112), EmptyDetector())


def test_detect_align_verify_end_to_end():
    # The whole point of the front-end: aligned clips still verify genuine and
    # reject every attack family (source >= target resolution to keep artifacts).
    det = WholeFrameDetector()
    verifier = FaceVerifier()
    verifier.enroll("alice", align_clip(generate_sequence("genuine", "alice", seed=1, size=112), det))
    live = verifier.verify(align_clip(generate_sequence("genuine", "alice", seed=9, size=112), det),
                           claimed_id="alice")
    assert live.verified
    for attack in ATTACK_KINDS:
        res = verifier.verify(align_clip(generate_sequence(attack, "alice", seed=9, size=112), det),
                              claimed_id="alice")
        assert not res.verified, f"{attack} slipped through the aligned pipeline"


class _FakeMTCNN:
    """Mimics facenet-pytorch's MTCNN.detect(img, landmarks=True)."""

    def detect(self, img, landmarks=False):
        boxes = np.array([[10.0, 10.0, 50.0, 60.0]])
        probs = np.array([0.99])
        lms = reference_landmarks(112)[None, ...]  # (1, 5, 2)
        return (boxes, probs, lms) if landmarks else (boxes, probs)


def test_mtcnn_adapter_wraps_injected_model():
    det = MTCNNDetector(model=_FakeMTCNN(), backend="facenet-pytorch")
    boxes = det.detect(generate_sequence("genuine", "alice", size=64).mean_frame())
    assert len(boxes) == 1
    assert isinstance(boxes[0], FaceBox)
    assert boxes[0].score == pytest.approx(0.99)
    assert boxes[0].landmarks.shape == (5, 2)


def test_mtcnn_adapter_handles_no_detection():
    class _NoFace:
        def detect(self, img, landmarks=False):
            return (None, None, None) if landmarks else (None, None)

    assert MTCNNDetector(model=_NoFace()).detect(np.zeros((40, 40, 3))) == []
