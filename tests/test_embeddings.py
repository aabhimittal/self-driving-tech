"""Tests for face recognition: embedding, matching, gallery."""

import numpy as np
import pytest

from facesentry.embeddings import FaceEmbedder, FaceGallery, cosine_similarity
from facesentry.synthetic import generate_sequence

SUBJECTS = [f"user_{i:02d}" for i in range(6)]


def test_cosine_similarity_basics():
    v = np.array([1.0, 2.0, 3.0])
    assert cosine_similarity(v, v) == pytest.approx(1.0)
    assert cosine_similarity(v, -v) == pytest.approx(-1.0)
    assert cosine_similarity(v, np.zeros(3)) == 0.0


def test_embedding_is_l2_normalised():
    emb = FaceEmbedder().embed(generate_sequence("genuine", "alice", seed=1))
    assert np.linalg.norm(emb) == pytest.approx(1.0, abs=1e-6)


def test_same_subject_matches_and_impostor_does_not():
    embedder = FaceEmbedder()
    protos = {s: embedder.embed(generate_sequence("genuine", s, seed=1)) for s in SUBJECTS}
    for s in SUBJECTS:
        own = cosine_similarity(embedder.embed(generate_sequence("genuine", s, seed=9)), protos[s])
        assert own > 0.9, f"{s} failed to match itself ({own:.3f})"
        for other in SUBJECTS:
            if other == s:
                continue
            imp = cosine_similarity(embedder.embed(generate_sequence("genuine", other, seed=9)), protos[s])
            assert imp < own


@pytest.mark.parametrize("attack", ["print", "replay", "deepfake", "mask"])
def test_recognition_is_robust_to_spoof(attack):
    # The whole point: a spoof of Alice must still RECOGNISE as Alice, so it is
    # caught by liveness, not by a recognition miss.
    embedder = FaceEmbedder()
    proto = embedder.embed(generate_sequence("genuine", "alice", seed=1))
    spoof = embedder.embed(generate_sequence(attack, "alice", seed=7))
    assert cosine_similarity(spoof, proto) > 0.9


def test_gallery_verify_and_identify():
    gallery = FaceGallery()
    for s in SUBJECTS:
        gallery.enroll(s, generate_sequence("genuine", s, seed=1))
    assert len(gallery) == len(SUBJECTS)

    # 1:1 verification against the correct identity succeeds...
    matched, sim = gallery.verify("user_00", generate_sequence("genuine", "user_00", seed=5))
    assert matched and sim > 0.9
    # ...and against the wrong identity fails.
    matched_wrong, _ = gallery.verify("user_01", generate_sequence("genuine", "user_00", seed=5))
    assert not matched_wrong

    # 1:N identification returns the right subject.
    sid, sim = gallery.identify(generate_sequence("genuine", "user_03", seed=5))
    assert sid == "user_03" and sim > 0.9


def test_identify_empty_gallery():
    sid, sim = FaceGallery().identify(generate_sequence("genuine", "alice"))
    assert sid is None and sim == 0.0
