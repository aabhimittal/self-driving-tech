# PAD validation: metrics and benchmarking on real datasets

FaceSentry's bundled numbers come from synthetic clips whose generators encode the
very assumptions the detector checks — great for regression-guarding the logic,
useless as a claim about the real world. To make a real accuracy claim you
validate on public **Presentation-Attack-Detection (PAD)** datasets using the
standard protocol. This page explains the metrics (implemented in
[`src/facesentry/pad.py`](../../src/facesentry/pad.py)) and how to plug a dataset
into the harness.

## Metrics (ISO/IEC 30107-3)

Convention: the liveness score is in `[0, 1]`, **higher = more bonafide**, and a
sample is predicted bonafide iff `score >= threshold`.

| Metric | Meaning |
|---|---|
| **APCER** | Attack Presentation Classification Error Rate — fraction of *attacks* accepted as bonafide. Computed **per attack instrument (PAI)**; the headline figure is the **worst (max) over PAIs**. |
| **BPCER** | Bonafide Presentation Classification Error Rate — fraction of *genuine* presentations wrongly rejected. |
| **ACER** | `(APCER + BPCER) / 2` at a fixed operating threshold. |
| **EER** | Equal Error Rate — where overall attack-acceptance (FAR) equals bonafide-rejection (FRR). Threshold-free. |
| **HTER** | `(FAR + FRR) / 2` at a threshold — typically the *dev-set* EER threshold applied to the *test* set. |

Reporting APCER as the worst PAI matters: a detector that crushes prints but folds
to replays is only as trustworthy as its replay APCER.

## Run the harness

```bash
python examples/pad_benchmark.py    # synthetic set; reports APCER/BPCER/ACER/EER/HTER
```

The harness is dataset-agnostic — `evaluate_pad` takes a scoring function and a
list of labelled samples:

```python
from facesentry.liveness import LivenessDetector
from facesentry.pad import PadSample, evaluate_pad

detector = LivenessDetector()
score = lambda clip: detector.analyze(clip).liveness_score

samples = [PadSample(clip, is_bonafide=..., pai="replay"), ...]
report = evaluate_pad(score, samples)          # threshold defaults to EER
print(report.format())
report_at_op = evaluate_pad(score, samples, threshold=0.5)
```

## Plugging in a real dataset

Write a loader that yields `PadSample(clip, is_bonafide, pai)`, where `clip` is a
`FrameSequence` of a **detected + aligned** face (use
[`align_clip`](../../src/facesentry/detection.py) with a real detector so the
rPPG regions land correctly). The recommended datasets:

| Dataset | Attacks (PAIs) | Notes |
|---|---|---|
| **Replay-Attack** (Idiap) | print, mobile/HD replay | Fixed train/dev/test; report HTER at dev-EER threshold. |
| **CASIA-FASD** | warped photo, cut photo, replay | 3 quality levels. |
| **OULU-NPU** | 2 print + 2 replay PAIs | 4 protocols (unseen conditions/PAIs/sensors); report APCER/BPCER/ACER per protocol. |
| **CelebA-Spoof / SiW / CelebDF** | print/replay/mask; CelebDF adds deepfakes | Large-scale; CelebDF is the one to stress the deepfake path. |

These require registration / an EULA — download them yourself; FaceSentry ships no
data. A typical frame-folder loader looks like:

```python
import numpy as np
from facesentry.types import FrameSequence
from facesentry.detection import align_clip, RetinaFaceDetector

def load_clip(frame_dir, fps, detector):
    frames = np.stack([load_image(p) / 255.0 for p in sorted(frame_dir.glob("*.png"))])
    return align_clip(FrameSequence(frames, fps=fps), detector, output_size=112)
```

## Protocol tips

- **Threshold selection.** Tune the operating threshold (`FusionConfig.
  logistic_bias` / the `evaluate_pad(threshold=...)`) on the **dev** split, then
  report on **test** unchanged. Never tune on test.
- **rPPG needs real video.** Single frames can't carry a pulse; the physiological
  cue is meaningful only on multi-second clips at a decent frame rate. On
  still-image PAD datasets, expect the spectral/reflectance cues to carry the load
  and the pulse term to be uninformative — weight accordingly in `FusionConfig`.
- **Resolution.** Align to the recognition model's native size (112 for ArcFace).
  Heavy up-sampling smooths the high-frequency artifacts the spectral cue relies
  on, so capture/align at or above native resolution.
- **Cross-dataset.** The honest test of generalisation is train/tune on one
  dataset and evaluate on another; expect APCER to rise on unseen PAIs.
