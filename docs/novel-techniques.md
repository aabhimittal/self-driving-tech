# Physiological–Spectral Cross-Consistency (PSCC)

This document describes the anti-fraud method at the core of FaceSentry: what it
measures, why it is more robust than scoring cues independently, and how each
presentation attack is defeated.

## Background: where face recognition fails

State-of-the-art face recognition is essentially solved for *matching* — deep
embeddings (ArcFace, FaceNet) separate identities with very low error. The open
problem for real deployments is **presentation-attack detection (PAD)**, a.k.a.
*liveness*: distinguishing a live human from an artefact that carries the right
face. The standard attack families are:

- **Print** — a photo on paper.
- **Replay** — a video played back on a screen.
- **Mask** — a 3D-printed or silicone mask.
- **Deepfake / face-swap** — a synthesised video.

A recognition-only system accepts *all* of these, because they all *look like*
the enrolled person. The interesting failure is therefore not "wrong identity"
but "right identity, wrong liveness."

## Two independent fingerprints of a live face

FaceSentry leans on two signals that are cheap to measure from an ordinary RGB
clip and expensive for an attacker to reproduce *together*.

### 1. Multi-region rPPG pulse (the physiological axis)

Remote photoplethysmography recovers the heartbeat from tiny, periodic changes in
skin colour as blood volume rises and falls. The signal is sub-percent in
amplitude but clearly periodic in the 0.7–4 Hz (42–240 bpm) band.

The key move is to extract it from **three separated regions** — forehead, left
cheek, right cheek — and measure two things:

- **Strength** — is there a clear spectral peak in the HR band? (present in a live
  face; absent in a print or a mask).
- **Coherence** — do the regions agree on the *same rate and phase*? One heart
  drives the whole face, so a genuine pulse is **coherent**. A replayed video
  preserves this (it's a recording of a real pulse); a deepfake does **not**,
  because synthesised skin has no single underlying blood-flow source, so its
  apparent pulse drifts in rate/phase from region to region.

Coherence is the robust part. An attacker can add a global flicker that mimics a
pulse peak, but making that flicker *physically consistent across the whole face*
is much harder — which is exactly what the cross-region check demands.

### 2. Image spectrum (the spectral axis)

A recapture device leaves a fingerprint in the 2D Fourier spectrum that live skin
does not:

- **Prints** add halftone/paper grain.
- **Screens** add an LCD/OLED sub-pixel grid and **moiré** interference.
- **Deepfakes** add GAN upsampling artefacts (a near-Nyquist "checkerboard").

All of these concentrate energy at **high radial frequencies**, often in sharp
peaks, whereas a natural face has a smooth ~`1/f` spectrum. We collapse this into
one `spectral_artifact` score from (a) the fraction of energy in the outer radial
band and (b) the peakiness of the strongest high-frequency ring.

## The novel part: cross-consistency

Most PAD systems score cues separately and threshold the average. That misses the
most informative signal of all — **whether the axes agree**.

Consider a high-quality **replay**. It is a recording of a real person, so it can
carry a genuine, coherent pulse *and* pass a naive pulse check. But it is shown on
a screen, so it *also* has strong spectral artifacts. A live capture never
produces both at once. PSCC encodes this with two interaction terms:

Let `phys = pulse_strength × pulse_coherence` (a **soft AND** — a live pulse must
be both present *and* coherent) and `artifact = spectral_artifact`. Then:

```
cross_consistency = phys × (1 − artifact)     # reward: live pulse AND clean image
conflict          = min(phys, artifact)       # penalty: pulse AND artifact together
```

- `cross_consistency` is high **only** when the physiological and spectral axes
  *both* say "live" — it rewards agreement, not just individual strength.
- `conflict` fires precisely in the replay case (and any injected-pulse attack):
  a pulse-like signal co-occurring with recapture artifacts. No genuine capture
  is in this state, so it is a high-confidence reject.

These, plus a weak `reflectance_consistency` cue (a live 3D face shows a specular
highlight that *moves*; a flat spoof does not), are fused:

```
raw = w_phys·phys + w_cross·cross_consistency + w_refl·reflectance
      − w_art·artifact − w_conflict·conflict
liveness = σ(gain · (raw − bias))
```

and the final decision is `verified = recognised(identity) AND liveness ≥ 0.5`.

All weights live in `FusionConfig`, so the operating point is tunable per
deployment without changing the physics.

## Why the soft-AND matters

Using a *product* of strength and coherence (rather than a weighted sum) is what
defeats deepfakes. A deepfake often leaks a strong per-region flicker — high
`pulse_strength` — but the regions disagree, so `pulse_coherence` is low. An
additive score would let the strong term paper over the weak one; the product
collapses to near-zero the moment either factor is missing. A heartbeat that isn't
coherent across the face isn't a heartbeat.

## How each attack is defeated

| Attack | `phys` | `artifact` | Decisive term |
|---|---|---|---|
| **Print** | ~0 (no pulse) | low | `phys ≈ 0` ⟹ low liveness |
| **Mask** | ~0 (no pulse) | low | `phys ≈ 0` ⟹ low liveness |
| **Replay** | can be high | **high** (moiré) | `−w_art·artifact` and `−w_conflict·conflict` |
| **Deepfake** | low (incoherent) | moderate–high (checkerboard) | soft-AND kills `phys`; artifact adds margin |
| **Genuine** | **high** | ~0 | `cross_consistency` high, penalties ~0 ⟹ accept |

## Relationship to prior work

The individual ingredients are grounded in the PAD literature — rPPG-based
liveness, multi-region pulse consistency (cf. Intel's *FakeCatcher* line of work
on biological signals in deepfake detection), and Fourier/texture analysis for
recapture detection. FaceSentry's contribution is the **explicit
cross-consistency modelling**: treating the *agreement (and disagreement) between*
the physiological and spectral axes — the `cross_consistency` reward and the
`conflict` penalty — as first-class features, rather than fusing independent
per-cue scores. That is what lets a single, interpretable model catch replay
(pulse *with* artifacts) and deepfake (strong *but* incoherent pulse) with the
same logic.

## Limitations and honest caveats

- The bundled numbers come from **synthetic** clips whose generators encode the
  assumptions the detector checks. They validate the *logic* and prevent
  regressions; they are **not** field accuracy. Real skin tones, motion, lighting
  and compression are far messier.
- rPPG needs a few seconds of reasonably stable video and adequate light; it
  degrades with heavy motion or low frame rates.
- A sufficiently advanced deepfake that synthesises a *coherent* multi-region
  pulse *and* removes upsampling artifacts would defeat the physiological and
  spectral axes — an arms race that motivates adding further independent cues
  (challenge-response, depth/IR, gaze/micro-motion).
- Real-world validation belongs on public PAD datasets (CASIA-FASD,
  Replay-Attack, OULU-NPU, CelebDF) with proper protocol-based metrics (APCER /
  BPCER / ACER).
