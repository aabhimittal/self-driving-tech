# Architecture

FaceSentry is a small, layered library. Each signal extractor is isolated so it
can be tested, tuned or replaced without touching the others; the fusion and
pipeline layers wire them together.

## Data flow

```
FrameSequence (T, H, W, 3)
        │
        ├──────────────► FaceEmbedder ──► embedding ──► FaceGallery (verify / identify)
        │                                                        │
        └──► LivenessDetector                                    │
                 ├─ rppg.analyze_pulse ......... strength, coherence, bpm
                 ├─ frequency.mean_spectral_artifact ... artifact
                 ├─ reflectance.reflectance_consistency . reflectance
                 └─ fusion.LivenessFuser ....... LivenessResult (score + reasons)
                                                                 │
                                          FaceVerifier.verify ◄──┘
                                                 │
                                          VerificationResult
                                   (verified = recognised AND live)
```

## Modules

| Module | Responsibility |
|---|---|
| `types.py` | Core dataclasses: `FrameSequence`, `LivenessSignals`, `LivenessResult`, `RecognitionResult`, `VerificationResult`, and the `DEFAULT_REGIONS` face-region map. The shared vocabulary every other module speaks. |
| `synthetic.py` | Deterministic generators for genuine and attack clips (`print`, `replay`, `mask`, `deepfake`). Identity depends only on `subject_id`; liveness cues depend only on `kind`. Makes the whole system runnable with no camera/data. |
| `embeddings.py` | `FaceEmbedder` (numpy per-channel low-frequency descriptor) and `FaceGallery` (1:1 verify, 1:N identify). Swap `embed()` for a production backbone. |
| `frequency.py` | `spectral_artifact_score` — 2D-FFT print/screen/moiré/checkerboard detector. |
| `rppg.py` | Multi-region remote-photoplethysmography: `pulse_strength` (spectral SNR) and `pulse_coherence` (cross-region rate/phase agreement). |
| `reflectance.py` | `reflectance_consistency` — moving-specular-highlight cue (a weak 3D-surface signal). |
| `fusion.py` | `FusionConfig` + `LivenessFuser` — the PSCC soft-AND, cross-consistency reward, conflict penalty, logistic calibration, and human-readable reasons. |
| `liveness.py` | `LivenessDetector` — runs every extractor and calls the fuser. |
| `pipeline.py` | `FaceVerifier` — recognition + liveness ⟹ a single accept/reject with a trust score. |
| `cli.py` | `facesentry demo` and `facesentry signals` entry points. |

## Design principles

- **One dependency.** Core is numpy-only; `Pillow` is optional and only for
  loading real images. This keeps the repo trivially runnable and testable.
- **Separable cues.** Every signal is a pure function of a clip (or an array).
  Adding a cue = new module + a weight in `FusionConfig`.
- **Interpretability.** The fuser returns *reasons*, not just a score, so a
  decision can be explained ("rejected: screen/print spectral artifacts").
- **Tunable operating point.** Thresholds and weights are data, not code, living
  in `FusionConfig`.
- **Same interface for synthetic and real.** Everything consumes a
  `FrameSequence`, so moving from the bundled generators to camera frames changes
  nothing downstream.

## Testing strategy

The `tests/` suite covers each layer in isolation (synthetic validity, embedding
match/impostor separation, FFT artifact discrimination, rPPG strength/coherence,
fusion soft-AND and conflict logic) plus an end-to-end matrix asserting genuine is
accepted and every attack family is rejected across multiple subjects and seeds.
It runs in a few seconds with no external data.

## Extension points

- **Recognition backbone** — reimplement `FaceEmbedder.embed()`.
- **New anti-fraud cue** — add a module returning a `[0, 1]` signal, surface it in
  `LivenessSignals`, and weight it in `FusionConfig`.
- **Calibration** — fit `logistic_gain` / `logistic_bias` to a target APCER/BPCER
  on real data.
