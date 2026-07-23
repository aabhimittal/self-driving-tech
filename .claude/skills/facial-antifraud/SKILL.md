---
name: facial-antifraud
description: >-
  Work on FaceSentry — the facial-recognition + anti-fraud (liveness /
  presentation-attack detection) codebase in this repo, built around the novel
  Physiological–Spectral Cross-Consistency (PSCC) method. Use this skill whenever
  the user wants to add, tune, debug, evaluate, or explain anything about
  liveness, anti-spoofing, presentation-attack detection (PAD), fraudster / spoof
  detection, deepfake or replay or print or mask detection, rPPG / pulse
  extraction, spectral / moiré / FFT artifact detection, the PSCC fusion or
  FusionConfig thresholds, the face embedder / recognition gallery, the synthetic
  clip generators, or the `facesentry` CLI, demo, or tests — even if they only say
  "the face project", "the fraud detector", "the liveness thing", or "make spoof
  detection better". Prefer this skill for any change under `src/facesentry/`,
  `tests/`, or `examples/` in this repository; it encodes how the pieces fit and
  how to keep genuine-vs-attack separation intact while editing.
---

# FaceSentry: facial recognition with anti-fraud (PSCC)

FaceSentry pairs face **recognition** with an anti-fraud **liveness** stage that
rejects presentation attacks (print, replay, mask, deepfake). The novel idea is
**Physiological–Spectral Cross-Consistency (PSCC)**: a live face has both a
region-coherent cardiac pulse (rPPG) and a clean image spectrum, and the
*agreement* between those axes is itself the strongest signal. The final decision
is `verified = recognised(identity) AND live`.

Read this file first, then open the reference files below only when you need them.

## Orientation — read these before editing

- **Method / theory:** `docs/facesentry/novel-techniques.md` (the PSCC math and why each
  attack fails). Read it before changing any signal extractor or the fusion.
- **Module map:** `docs/facesentry/architecture.md` (what each file does and the data flow).
- **API cheatsheet:** `references/api.md` (types and entry points at a glance).
- **Extending / tuning:** `references/extending.md` (add a cue, swap the embedder,
  wire detection/alignment, move the operating point without breaking things).
- **PAD validation:** `docs/facesentry/pad-validation.md` (APCER/BPCER/ACER/EER
  metrics and how to benchmark on real datasets).

## The pipeline in one picture

```
raw clip ──[optional] detection.align_clip(detector) ──► aligned clip
clip (T,H,W,3 float in [0,1])
  ├─ FaceEmbedder / OnnxFaceEmbedder + FaceGallery ──► identity (verify / identify)
  └─ LivenessDetector
       ├─ rppg.analyze_pulse ........ pulse_strength, pulse_coherence, bpm
       ├─ frequency.mean_spectral_artifact ... spectral_artifact
       ├─ reflectance.reflectance_consistency . reflectance_consistency
       └─ fusion.LivenessFuser ...... liveness_score + reasons
FaceVerifier.verify ──► VerificationResult (verified = recognised AND live)

Offline: pad.evaluate_pad(score_fn, samples) ──► APCER/BPCER/ACER/EER/HTER
```

Everything consumes a `FrameSequence`, so synthetic clips and real camera frames
are interchangeable.

## Golden rules (why the code is shaped the way it is)

1. **Liveness is a soft AND, not an average.** Physiological evidence is
   `pulse_strength × pulse_coherence` (see `fusion.LivenessFuser.
   physiological_evidence`). This is deliberate: a deepfake leaks a *strong but
   region-incoherent* pulse, and a product collapses to ~0 when either factor is
   missing, whereas a weighted sum would let the strong term hide the weak one.
   **Do not turn this back into an additive blend** without re-checking deepfake
   rejection.

2. **Cross-consistency and conflict are first-class features.**
   `cross_consistency = phys·(1−artifact)` rewards the axes agreeing;
   `conflict = min(phys, artifact)` catches a *replay* (real recorded pulse **and**
   screen moiré — a state no genuine capture reaches). These two terms are the
   novelty; keep them when refactoring the fuser.

3. **A spoof must still RECOGNISE as the enrolled person.** The embedder works on
   a downsampled, per-colour-channel signature so high-frequency spoof artifacts
   (moiré, checkerboard, noise) average away while low-frequency identity
   survives. The interesting rejection is "recognised but not live", **not** a
   recognition miss. If a change makes attacks fail recognition instead of
   liveness, that's a regression.

4. **Thresholds live in `FusionConfig`, not in code.** Tune weights /
   `logistic_gain` / `logistic_bias` there; don't scatter magic numbers.

5. **Signals are `[0, 1]` and each cue is a pure function of a clip.** Adding a
   cue = new module returning a normalised score + a field in `LivenessSignals` +
   a weight in `FusionConfig`.

## Everyday commands

```bash
pip install -e ".[dev]"          # first time
facesentry demo -v               # genuine vs every attack, with per-cue signals
facesentry signals --kind replay # raw signals for one generated clip (calibration)
pytest                           # full suite (~seconds, no external data)
python examples/demo.py          # scripted end-to-end walkthrough
```

## Verifying a change (do this every time)

After editing any extractor, generator, or the fusion, confirm you did not break
genuine-vs-attack separation:

1. `pytest` — the suite asserts genuine is accepted and every attack family is
   rejected across subjects/seeds. It must stay green.
2. Run the bundled evaluation for a wider, quantitative check:
   ```bash
   python .claude/skills/facial-antifraud/scripts/evaluate.py
   ```
   It sweeps many synthetic identities and reports end-to-end accuracy, the
   genuine-vs-attack liveness margin, and recognition match/impostor separation.
   Healthy targets: **100% end-to-end**, liveness margin **> 0.4**, impostor
   similarity **< 0.5** with same-subject match **> 0.9**.
3. If you moved the operating point, re-run `facesentry demo -v` and sanity-check
   the `reasons` — a rejection should *lead with the cue that caused it*.

## Common tasks → where to work

| Task | Start here |
|---|---|
| Add a new anti-fraud cue | `references/extending.md`, then a new `src/facesentry/<cue>.py` |
| Tune false-accept / false-reject rate | `FusionConfig` in `src/facesentry/fusion.py` |
| Plug in a real recognition model | `OnnxFaceEmbedder` in `src/facesentry/deep_embeddings.py` (ArcFace/FaceNet); or `FaceEmbedder` in `embeddings.py` |
| Add / adjust an attack type | `src/facesentry/synthetic.py` (keep identity kind-independent) |
| Wire face detection / alignment | `src/facesentry/detection.py` + `alignment.py`; use `align_clip` (detect once, warp all frames) |
| Validate on a PAD dataset | `src/facesentry/pad.py` + `examples/pad_benchmark.py`; see `docs/facesentry/pad-validation.md` |
| Explain the method to someone | `docs/facesentry/novel-techniques.md` |
| Debug a misclassification | `facesentry signals --kind <k>`, inspect `LivenessSignals` |

## Guardrails

FaceSentry is a defensive PAD / anti-spoofing tool and a research/education demo.
Keep changes on that footing: improve detection of spoofs, don't add capabilities
whose purpose is to *defeat* liveness systems, harvest biometric data, or identify
private individuals. The bundled numbers come from synthetic generators that
encode the detector's own assumptions — never present them as field accuracy;
point to real PAD datasets (CASIA-FASD, Replay-Attack, OULU-NPU, CelebDF) for
that.
