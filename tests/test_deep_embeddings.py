"""Tests for the ONNX ArcFace/FaceNet embedder.

These exercise the full preprocess -> infer -> L2-normalise path and the
FaceGallery/FaceVerifier integration **without** onnxruntime or a model file, by
injecting a tiny fake session. The fake maps its input batch to a deterministic
embedding, so identity separation flows through exactly as it would with a real
model — what we are verifying here is the plumbing (shapes, layout, colour order,
normalisation, interface), not a real network's accuracy.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from facesentry import FaceVerifier
from facesentry.deep_embeddings import OnnxFaceEmbedder
from facesentry.embeddings import FaceGallery, cosine_similarity
from facesentry.synthetic import generate_sequence


class FakeSession:
    """Minimal stand-in for onnxruntime.InferenceSession.

    ``fn`` maps the preprocessed input batch to a ``(1, D)`` embedding.
    """

    def __init__(self, fn, input_name="data"):
        self._fn = fn
        self._input_name = input_name
        self.last_input = None

    def get_inputs(self):
        return [SimpleNamespace(name=self._input_name)]

    def run(self, output_names, feed):
        x = feed[self._input_name]
        self.last_input = x
        return [np.asarray(self._fn(x), dtype=np.float32)]


def _downsample_embedding_fn(batch):
    """A deterministic, identity-separable 'model': coarse per-channel signature.

    Accepts NCHW or NHWC; pools each channel to an 8x8 grid and flattens. Two
    captures of the same face give near-identical outputs; different faces differ.
    """
    x = np.asarray(batch, dtype=np.float64)[0]  # drop batch dim
    if x.shape[0] == 3:  # NCHW -> HWC
        x = np.transpose(x, (1, 2, 0))
    h, w, _ = x.shape
    ys = np.linspace(0, h, 9).astype(int)
    xs = np.linspace(0, w, 9).astype(int)
    feats = []
    for c in range(3):
        for i in range(8):
            for j in range(8):
                feats.append(x[ys[i]:ys[i + 1] or h, xs[j]:xs[j + 1] or w, c].mean())
    return np.asarray(feats)[None, :]


def _embedder(**kwargs):
    return OnnxFaceEmbedder(session=FakeSession(_downsample_embedding_fn), **kwargs)


def test_requires_model_or_session():
    with pytest.raises(ValueError):
        OnnxFaceEmbedder()


@pytest.mark.parametrize("layout,size", [("NCHW", 112), ("NHWC", 160)])
def test_preprocess_shape_and_layout(layout, size):
    emb = _embedder(layout=layout, input_size=size)
    batch = emb.preprocess(generate_sequence("genuine", "alice", seed=1).mean_frame())
    if layout == "NCHW":
        assert batch.shape == (1, 3, size, size)
    else:
        assert batch.shape == (1, size, size, 3)
    assert batch.dtype == np.float32


def test_arcface_preset_normalisation_range():
    emb = OnnxFaceEmbedder.arcface(session=FakeSession(_downsample_embedding_fn))
    assert emb.input_size == 112 and emb.color == "BGR" and emb.layout == "NCHW"
    batch = emb.preprocess(np.ones((50, 50, 3)))  # all-white -> (255-127.5)/127.5 = 1
    assert np.allclose(batch, 1.0, atol=1e-4)


def test_facenet_preset_standardises():
    emb = OnnxFaceEmbedder.facenet(session=FakeSession(_downsample_embedding_fn))
    assert emb.input_size == 160 and emb.layout == "NHWC"
    batch = emb.preprocess(generate_sequence("genuine", "bob", seed=1).mean_frame())
    # Per-image standardisation -> ~zero mean, ~unit std.
    assert abs(batch.mean()) < 1e-3
    assert abs(batch.std() - 1.0) < 1e-2


def test_embedding_is_l2_normalised_by_default():
    vec = _embedder().embed(generate_sequence("genuine", "alice", seed=1))
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-6)


def test_normalize_output_can_be_disabled():
    vec = _embedder(normalize_output=False).embed(generate_sequence("genuine", "alice", seed=1))
    assert not np.isclose(np.linalg.norm(vec), 1.0)


def test_color_order_reverses_channels():
    img = np.zeros((20, 20, 3))
    img[..., 0] = 1.0  # pure red in RGB
    rgb = _embedder(color="RGB").preprocess(img)  # NCHW: channel 0 is red
    bgr = _embedder(color="BGR").preprocess(img)  # channel 0 should now be blue(=0)
    assert rgb[0, 0].mean() > bgr[0, 0].mean()


def test_matches_same_subject_separates_impostors():
    embedder = _embedder()
    gallery = FaceGallery(embedder=embedder)
    subjects = [f"user_{i}" for i in range(5)]
    for s in subjects:
        gallery.enroll(s, generate_sequence("genuine", s, seed=1))
    for s in subjects:
        own = cosine_similarity(embedder.embed(generate_sequence("genuine", s, seed=9)),
                                gallery._embeddings[s])
        assert own > 0.9
        for other in subjects:
            if other != s:
                imp = cosine_similarity(embedder.embed(generate_sequence("genuine", other, seed=9)),
                                        gallery._embeddings[s])
                assert imp < own


def test_plugs_into_faceverifier_end_to_end():
    # Same recognise-then-prove-liveness contract, but with the ONNX embedder.
    verifier = FaceVerifier(embedder=_embedder())
    verifier.enroll("alice", generate_sequence("genuine", "alice", seed=1))
    live = verifier.verify(generate_sequence("genuine", "alice", seed=9), claimed_id="alice")
    spoof = verifier.verify(generate_sequence("replay", "alice", seed=9), claimed_id="alice")
    assert live.verified
    assert not spoof.verified
    assert spoof.recognition.matched  # spoof still recognised as alice
