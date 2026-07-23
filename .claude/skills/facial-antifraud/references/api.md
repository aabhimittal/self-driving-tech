# FaceSentry API cheatsheet

Quick reference for the public surface. Full behaviour is in the module
docstrings; the theory is in `docs/facesentry/novel-techniques.md`.

## Core types (`facesentry.types`)

- `FrameSequence(frames, fps=30.0, subject_id=None)` — a clip; `frames` is
  `(T, H, W, 3)` float in `[0, 1]`, `T ≥ 2`. Helpers: `.mean_frame()`,
  `.region_pixels(region)`, `.num_frames/.height/.width`.
- `DEFAULT_REGIONS` — dict of `forehead / left_cheek / right_cheek` fractional
  boxes used by rPPG.
- `LivenessSignals` — `pulse_strength, pulse_coherence, spectral_artifact,
  reflectance_consistency, cross_consistency, dominant_bpm`; `.as_dict()`.
- `LivenessResult` — `is_live, liveness_score, signals, reasons`.
- `RecognitionResult` — `similarity, matched, subject_id`.
- `VerificationResult` — `verified, decision, trust_score, liveness,
  recognition, threshold`; `.summary()`.

## Recognition (`facesentry.embeddings`)

- `FaceEmbedder(grid=14).embed(clip_or_image) -> np.ndarray` (L2-normalised).
- `FaceGallery(embedder=None)`: `.enroll(id, clip)`, `.verify(id, clip,
  threshold=0.5) -> (matched, sim)`, `.identify(clip, threshold=0.5) ->
  (subject_id|None, sim)`.
- `cosine_similarity(a, b) -> float`.
- `deep_embeddings.OnnxFaceEmbedder(model_path=None, *, session=None, input_size=112,
  layout="NCHW", color="RGB", mean=127.5, std=127.5, standardize=False,
  normalize_output=True, providers=None)` — real ArcFace/FaceNet backbone behind
  the `FaceEmbedder` interface. Presets `.arcface(path)`, `.facenet(path)`. Inject
  `session=` to test without onnxruntime/a model.

## Detection & alignment (`facesentry.detection`, `facesentry.alignment`)

- `detection.align_clip(clip, detector=None, *, output_size=112) -> FrameSequence`
  — detect once on the mean frame, warp **all** frames with the same transform
  (preserves rPPG). Defaults to `WholeFrameDetector`.
- Detectors (all yield `list[FaceBox]`, best first): `WholeFrameDetector()`
  (dependency-free), `MTCNNDetector(model=None, backend="facenet-pytorch"|"mtcnn")`,
  `RetinaFaceDetector(model=None)` (insightface). Inject `model=` to test/avoid deps.
- `FaceBox(bbox(4), landmarks(5,2), score)`.
- `alignment.align_face(image, landmarks(5,2), output_size=112) -> crop`;
  `similarity_transform(src, dst)` (Umeyama 2x3), `warp_affine(image, M, (h,w))`,
  `reference_landmarks(output_size)` (ArcFace 5-point template).

## PAD validation (`facesentry.pad`)

- `evaluate_pad(score_fn, samples, *, threshold=None) -> PadReport` — `score_fn:
  clip -> liveness [0,1]`; `threshold=None` uses the EER threshold. `PadReport`
  has `apcer/bpcer/acer/eer/hter/apcer_per_pai` and `.format()`.
- `PadSample(clip, is_bonafide, pai)`; `synthetic_pad_dataset(n_subjects, seeds_per_kind)`.
- Metric fns: `apcer/bpcer/acer/eer/hter/far_frr/apcer_per_pai` (higher score = bonafide).

## Anti-fraud signal extractors

- `rppg.analyze_pulse(clip) -> (strength, coherence, bpm)`;
  `rppg.pulse_strength(signal, fps)`, `rppg.pulse_coherence(series, fps)`.
- `frequency.spectral_artifact_score(image) -> [0,1]`;
  `frequency.mean_spectral_artifact(frames)`.
- `reflectance.reflectance_consistency(frames) -> [0,1]`.

## Fusion (`facesentry.fusion`)

- `FusionConfig(...)` — weights `w_physiological, w_cross, w_reflectance,
  w_artifact, w_conflict`; exponents `strength_exponent, coherence_exponent`;
  calibration `logistic_gain, logistic_bias, decision_threshold`.
- `LivenessFuser(config).fuse(signals) -> LivenessResult`;
  `.physiological_evidence(strength, coherence)` (the soft AND).

## Liveness + pipeline

- `LivenessDetector(config=None)`: `.extract_signals(clip)`, `.analyze(clip) ->
  LivenessResult`.
- `FaceVerifier(recognition_threshold=0.5, fusion_config=None, embedder=None)`:
  `.enroll(id, clip)`, `.verify(clip, claimed_id=None) -> VerificationResult`.

## Synthetic data (`facesentry.synthetic`)

- `generate_sequence(kind="genuine", subject_id="subject_00", *, num_frames=150,
  fps=30.0, size=48, bpm=72.0, seed=None) -> FrameSequence`.
- `kind ∈ {"genuine","print","replay","mask","deepfake"}`; `ATTACK_KINDS`,
  `ALL_KINDS`. Identity depends only on `subject_id`; liveness cues only on
  `kind`. Deterministic given `(subject_id, kind, seed)`.

## Minimal example

```python
from facesentry import FaceVerifier
from facesentry.synthetic import generate_sequence

v = FaceVerifier()
v.enroll("alice", generate_sequence("genuine", "alice"))
r = v.verify(generate_sequence("deepfake", "alice"), claimed_id="alice")
print(r.summary(), r.liveness.reasons)
```
