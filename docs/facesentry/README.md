# FaceSentry

**AI facial recognition with a novel physiological–spectral anti-fraud layer.**

Face recognition on its own is easy to defraud: hold up a printed photo, replay a
video on a phone, wear a 3D mask, or feed in a deepfake, and a plain matcher will
happily say *"yes, that's Alice."* FaceSentry adds a fraud-detection stage that
answers the harder question — *"is this a **live**, real Alice in front of the
camera right now?"* — using a technique we call **Physiological–Spectral
Cross-Consistency (PSCC)**.

> The repository is fully self-contained. It ships with synthetic face-clip
> generators, so every example, test and benchmark runs with **no camera, no
> dataset and no pretrained model** — only `numpy`.

---

## The idea in one paragraph

A genuine, living face carries two independent, hard-to-fake fingerprints:

1. a faint **cardiac pulse** — every heartbeat changes skin colour by a fraction
   of a percent (remote photoplethysmography, *rPPG*) — that is **coherent across
   the whole face** because one heart drives it, and
2. a **clean image spectrum**, because real skin isn't a screen or a sheet of
   paper.

Each spoof breaks at least one of these, and — this is the novel part — **the
agreement between the two signals is itself evidence**. A high-quality replay can
carry a real pulse (it's a recording of a real person) *and* screen moiré at the
same time; that pulse/artifact **conflict** never occurs in a genuine capture, so
PSCC treats it as a strong reject. See
[`docs/novel-techniques.md`](novel-techniques.md) for the full method.

## What each attack trips on

| Presentation | Coherent pulse? | Clean spectrum? | Caught by |
|---|:---:|:---:|---|
| **Genuine** live face | ✅ | ✅ | — (accepted) |
| **Printed photo** | ❌ no pulse | ✅ | absent pulse |
| **Replayed video** (screen) | ✅ (recorded) | ❌ moiré | spectral artifact **+ pulse/artifact conflict** |
| **3D mask** | ❌ no blood flow | ✅ | absent pulse |
| **Deepfake** | ❌ region-incoherent | ❌ GAN checkerboard | incoherent pulse + spectral artifact |

Crucially, a spoof of Alice still **recognises as Alice** — it is rejected by the
liveness stage, not by a recognition miss. That is the interesting, realistic
failure mode this project targets.

## Quickstart

```bash
pip install -e .          # or: pip install -r requirements.txt
facesentry demo -v        # enrol + verify genuine vs every attack family
```

```text
presentation decision                                          trust   live
---------------------------------------------------------------------------
OK genuine   ACCEPT: alice (live)                               1.00   1.00
OK print     REJECT: alice recognised but not live — weak/absent pulse ...   0.14   0.14
OK replay    REJECT: alice recognised but not live — screen/print spectral artifacts ...   0.24   0.24
OK mask      REJECT: alice recognised but not live — weak/absent pulse ...   0.04   0.04
OK deepfake  REJECT: alice recognised but not live — screen/print spectral artifacts ...   0.05   0.05
```

### Library usage

```python
from facesentry import FaceVerifier
from facesentry.synthetic import generate_sequence

verifier = FaceVerifier()
verifier.enroll("alice", generate_sequence("genuine", "alice"))

live  = verifier.verify(generate_sequence("genuine", "alice"), claimed_id="alice")
spoof = verifier.verify(generate_sequence("replay",  "alice"), claimed_id="alice")

print(live.summary())   # ACCEPT: alice (live) | trust=1.00 | live=1.00 | id_sim=1.00
print(spoof.summary())  # REJECT: alice recognised but not live — ... | live=0.24 ...
for reason in spoof.liveness.reasons:
    print("  -", reason)
```

Feeding **real** frames instead of synthetic ones is the same call — build a
`FrameSequence(frames, fps=...)` where `frames` is a `(T, H, W, 3)` float array in
`[0, 1]` (a cropped, roughly aligned face over ~3–5 seconds). Decode the video
however you like (OpenCV, imageio, PyAV); FaceSentry only needs the array.

## How it fits together

```
             ┌─────────────────────────── FaceVerifier ───────────────────────────┐
 clip ──▶    │  FaceEmbedder + FaceGallery   ──▶  recognised identity              │
 (T,H,W,3)   │  LivenessDetector                                                   │
             │     ├─ rPPG  ─────────▶ pulse strength + cross-region coherence     │
             │     ├─ frequency ─────▶ spectral artifact score                     │
             │     ├─ reflectance ───▶ moving-highlight consistency                │
             │     └─ PSCC fusion ───▶ liveness score + reasons                    │
             │  decision = recognised AND live                                     │
             └────────────────────────────────────────────────────────────────────┘
```

See [`docs/architecture.md`](architecture.md) for the module-by-module map.

## Results on the bundled generators

Across 20 synthetic identities × every attack family (see
[`examples/demo.py`](../../examples/demo.py) and the test suite):

- **End-to-end verification:** 100% correct — 0 false-accepts, 0 false-rejects.
- **Liveness separation:** genuine liveness scores ≥ 0.99 vs. attacks ≤ 0.49.
- **Recognition:** same-subject match ≥ 0.99, impostor ≤ 0.45 (a wide margin), and
  recognition is stable across all spoof types of the same person.

These numbers describe the synthetic sandbox, whose generators encode the very
assumptions the detector checks — they demonstrate the method and guard against
regressions, **not** field accuracy. Validating on real presentation-attack data
(e.g. CASIA-FASD, Replay-Attack, CelebDF) is the natural next step.

## Extending to production

FaceSentry is designed to be swapped part-by-part:

- **Recognition** — the numpy embedder is a placeholder. Implement `FaceEmbedder.
  embed()` with a real backbone (ArcFace, FaceNet) returning an L2-normalised
  vector; `FaceGallery` and the pipeline are unchanged.
- **Operating point** — tune `FusionConfig` weights / `logistic_bias` against your
  labelled data to hit a target false-accept rate.
- **New cues** — each signal lives in its own module (`rppg`, `frequency`,
  `reflectance`); add one and give it a weight in `FusionConfig`.

## Development

```bash
pip install -e ".[dev]"
pytest                    # 54 tests, runs in a few seconds
```

## Project layout

```
src/facesentry/      core library (types, synthetic, embeddings, rppg,
                     frequency, reflectance, fusion, liveness, pipeline, cli)
tests/               pytest suite
docs/                architecture + the novel-technique write-up
examples/demo.py     runnable end-to-end walkthrough
.claude/skills/      "facial-antifraud" Claude Skill for working in this repo
```

## License

MIT — see [LICENSE](../../LICENSE).

---

*FaceSentry is a research/education demonstration of liveness and
presentation-attack detection. It is not certified for security-critical
biometric authentication; validate against real attack data and independent
review before any such use.*
