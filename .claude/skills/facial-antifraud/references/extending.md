# Extending and tuning FaceSentry

Concrete recipes for the most common changes. After any of them, run the
verification steps from `SKILL.md` ("Verifying a change").

## Add a new anti-fraud cue

Cues are pure functions of a clip that return a `[0, 1]` score (higher = more
live, or more spoof — your choice, just be consistent and weight it accordingly).

1. **Create the extractor** — `src/facesentry/<cue>.py`, e.g.
   ```python
   def blink_rate_consistency(frames) -> float:
       ...  # return a score in [0, 1]
   ```
   Keep it numpy-only and resolution-independent (normalise by clip size / fps).

2. **Surface it in `LivenessSignals`** (`types.py`): add a field and include it in
   `as_dict()`.

3. **Extract it** in `LivenessDetector.extract_signals` (`liveness.py`).

4. **Weight it** in `FusionConfig` and use it in `LivenessFuser.fuse` (`fusion.py`).
   Start with a *small* weight so it supports rather than dominates the pulse and
   spectral terms, then tune.

5. **Explain it** — add a branch in `LivenessFuser._explain` so a rejection driven
   by the new cue produces a readable reason (remember: concerns lead, positives
   trail).

6. **Test it** — add `tests/test_<cue>.py` with a clear-signal-high /
   no-signal-low pair, and make sure the end-to-end matrix in
   `tests/test_pipeline.py` still passes.

## Move the operating point (false-accept vs false-reject)

Everything is in `FusionConfig` (`fusion.py`):

- Raise `logistic_bias` ⟹ stricter (fewer false-accepts, more false-rejects).
- Lower it ⟹ more permissive.
- `logistic_gain` controls how sharp the accept/reject transition is.
- Per-cue trust is `w_physiological / w_cross / w_reflectance`; per-cue penalty is
  `w_artifact / w_conflict`.

Calibrate against labelled data by scanning `logistic_bias` for your target
APCER/BPCER rather than hand-editing thresholds elsewhere. The
`decision_threshold` (default 0.5) is the cut on the already-calibrated score.

## Plug in a real recognition backbone

The numpy `FaceEmbedder` is a stand-in. For a trained model, use the bundled
`OnnxFaceEmbedder` (`src/facesentry/deep_embeddings.py`), which wraps any ONNX
ArcFace/FaceNet behind the same interface:

```python
from facesentry.deep_embeddings import OnnxFaceEmbedder
verifier = FaceVerifier(embedder=OnnxFaceEmbedder.arcface("arcface.onnx"),
                        recognition_threshold=0.35)
```

- `onnxruntime` is optional (`pip install ".[onnx]"`), imported lazily; a
  `session=` can be injected (that's how the tests run with no model — see
  `tests/test_deep_embeddings.py`).
- Presets: `.arcface(...)` (112, BGR, `(x-127.5)/127.5`, NCHW) and `.facenet(...)`
  (160, RGB, per-image standardise, NHWC). Override any of `input_size / layout /
  color / mean / std / standardize / normalize_output`.
- Do face detection + alignment upstream; pass the aligned crop or a clip of them.

To use a totally different model, implement any object with an L2-normalised
`embed(clip_or_image)` and pass it as `embedder=`. Re-tune `recognition_threshold`
for the new embedding's similarity scale.

Keep the *robustness contract*: a spoof of a person should still match that
person (so it's caught by liveness). If your embedder is sensitive to
print/screen artifacts, add a mild low-pass before embedding.

## Wire face detection + alignment (`detection.py`, `alignment.py`)

Real captures aren't pre-cropped, so put detection + alignment in front:

```python
from facesentry.detection import align_clip, RetinaFaceDetector  # or MTCNNDetector
aligned = align_clip(raw_clip, RetinaFaceDetector(), output_size=112)
result = verifier.verify(aligned, claimed_id="alice")
```

- **Detect once, warp all frames.** `align_clip` detects on the mean frame and
  reuses one transform for the whole clip. Do **not** re-detect per frame — the
  jitter destroys the rPPG pulse. This is the key invariant of the front-end.
- **New detector** = a class with `detect(image) -> list[FaceBox]` (bbox +
  5 landmarks + score). Wrap real ones with an injectable `model=` (like
  `MTCNNDetector`/`RetinaFaceDetector`) so tests need no heavy deps or weights.
- **Alignment** is Umeyama similarity onto the ArcFace 5-point template
  (`alignment.py`); it's pure numpy and resolution-independent. Align at the
  model's native size — heavy up-sampling smooths the artifacts the spectral cue
  needs, so keep the source ≥ the target resolution.

## Validate on a PAD dataset (`pad.py`)

Metrics follow ISO/IEC 30107-3: `evaluate_pad(score_fn, samples)` →
`PadReport(apcer, bpcer, acer, eer, hter, apcer_per_pai)`. `score_fn` maps a clip
to a liveness score (higher = bonafide). Write a loader that yields
`PadSample(aligned_clip, is_bonafide, pai)` for CASIA-FASD / Replay-Attack /
OULU-NPU / CelebDF (see `docs/facesentry/pad-validation.md`). Tune the operating
threshold on **dev**, report on **test**. APCER is the **worst** PAI, so always
break results out per attack type.

## Add or adjust an attack type (`synthetic.py`)

Attacks live in `generate_sequence`. Two invariants:

- **Identity depends only on `subject_id`** (via `_identity_texture`). An attack
  clip must keep the subject's identity so recognition still matches it. Add your
  perturbation *on top of* the shared texture; don't reseed identity per kind.
- **Liveness cues depend only on `kind`.** Encode how the attack breaks physiology
  or the spectrum:
  - no pulse → don't call `_add_regional_pulse` (print, mask);
  - recorded-but-recaptured → coherent pulse + `_add_grid` moiré (replay);
  - synthetic → `_add_regional_pulse(..., incoherent_freq=True)` + a near-Nyquist
    `_add_grid` checkerboard (deepfake).

Register the new kind in `ALL_KINDS` / `ATTACK_KINDS`, then extend the tests.

## Debugging a misclassification

1. `facesentry signals --kind <k> --subject <s> --seed <n>` prints the raw
   `LivenessSignals`, the score, and the reasons for one clip.
2. Compare against a genuine clip of the same subject — which signal moved the
   wrong way?
3. If a *cue* is wrong, fix the extractor and add a unit test that pins the
   corrected behaviour. If the *fusion* is wrong, adjust `FusionConfig` weights,
   not the extractor.
4. Re-run `scripts/evaluate.py` to confirm the fix generalises across subjects,
   not just the one seed you were looking at.
