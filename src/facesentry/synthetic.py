"""Synthetic face-clip generators.

FaceSentry ships with generators so the whole pipeline is runnable, testable and
demonstrable **without a camera, a dataset, or any pretrained model**. Each clip
is a physically-motivated caricature rather than a photorealistic face:

* A **genuine** clip carries a real cardiac pulse — a small, phase-*coherent*
  green-channel modulation shared across the forehead and both cheeks — on top of
  a smooth, natural spectrum.
* Each **attack** clip deliberately violates one or more of the assumptions the
  detector relies on (no pulse, region-incoherent pulse, screen moire, synthesis
  artifacts), while preserving the subject's identity texture so the *recognition*
  stage still matches. That separation — same identity, broken liveness — is what
  makes the anti-fraud problem interesting.

The identity texture depends only on ``subject_id``; the liveness cues depend only
on ``kind``. Generation is fully deterministic given ``(subject_id, kind, seed)``.
"""

from __future__ import annotations

import hashlib
from typing import List

import numpy as np

from .types import DEFAULT_REGIONS, FrameSequence

ATTACK_KINDS: List[str] = ["print", "replay", "mask", "deepfake"]
ALL_KINDS: List[str] = ["genuine"] + ATTACK_KINDS


def _seed_for(subject_id: str, kind: str, seed: int | None) -> int:
    """Derive a stable 32-bit seed from the identity/kind (or use an override)."""
    if seed is not None:
        return int(seed) & 0xFFFFFFFF
    digest = hashlib.sha256(f"{subject_id}|{kind}".encode()).hexdigest()
    return int(digest[:8], 16)


def _identity_texture(subject_id: str, size: int) -> np.ndarray:
    """Build a smooth, per-subject base face texture of shape ``(H, W, 3)``.

    Identity is encoded as a handful of low-frequency 2D waves plus a per-subject
    colour bias. It is stable across frames, so it survives temporal averaging and
    gives the embedder something consistent to latch onto.
    """
    # Identity RNG is keyed to the subject only, so the same person looks the same
    # whether the clip is genuine or an attack.
    rng = np.random.default_rng(int(hashlib.sha256(subject_id.encode()).hexdigest()[:8], 16))
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) / float(size)
    # A distinctive per-subject skin tone plus a per-subject low-frequency texture.
    # Wider spreads here simply make the synthetic identities easier to tell apart;
    # the recognition stage still has to earn the separation.
    color_bias = rng.uniform(-0.16, 0.16, size=3)
    base_level = 0.5 + rng.uniform(-0.06, 0.06)
    tex = np.empty((size, size, 3), dtype=np.float64)
    for c in range(3):
        pattern = np.zeros((size, size), dtype=np.float64)
        for _ in range(5):
            fx, fy = rng.uniform(0.5, 3.0, size=2)
            phase = rng.uniform(0.0, 2 * np.pi)
            amp = rng.uniform(0.05, 0.14)
            pattern += amp * np.sin(2 * np.pi * (fx * xx + fy * yy) + phase)
        tex[..., c] = base_level + color_bias[c] + pattern
    # A fixed fine-grain component (same every frame) adds identity-bearing detail.
    tex += rng.normal(0.0, 0.012, size=(size, size, 3))
    return np.clip(tex, 0.0, 1.0)


def _region_mask(size: int, region) -> np.ndarray:
    """Boolean ``(H, W)`` mask for a fractional region box."""
    r0, r1, c0, c1 = region
    mask = np.zeros((size, size), dtype=bool)
    rs, re = int(r0 * size), max(int(r1 * size), int(r0 * size) + 1)
    cs, ce = int(c0 * size), max(int(c1 * size), int(c0 * size) + 1)
    mask[rs:re, cs:ce] = True
    return mask


def _add_regional_pulse(
    frames: np.ndarray,
    fps: float,
    bpm: float,
    amplitude: float,
    rng: np.random.Generator,
    *,
    coherent_phase: bool = True,
    incoherent_freq: bool = False,
) -> None:
    """Inject a green-channel blood-flow pulse into the three rPPG regions.

    The two flags model the two ways an "apparent" pulse can fail to be a real
    heartbeat:

    * ``coherent_phase`` — when True the regions share one phase (a single heart).
      A *replay* of genuine video keeps this (it's a recording of a real pulse),
      which is why replays must be caught by their screen artifacts, not by rPPG.
    * ``incoherent_freq`` — when True each region beats at a *different* rate.
      This has no physiological analogue and is characteristic of a *deepfake*,
      whose synthesized skin lacks a consistent global blood-flow signal.
    """
    t = np.arange(frames.shape[0]) / fps
    base_phase = rng.uniform(0.0, 2 * np.pi)
    # For an incoherent (deepfake-like) pulse, hand each region a deterministically
    # well-separated heart rate (plus jitter) so the regions reliably *disagree* —
    # a physically impossible state for one real heart.
    offsets = rng.permutation(np.array([-30.0, 0.0, 30.0]))
    for idx, region in enumerate(DEFAULT_REGIONS.values()):
        mask = _region_mask(frames.shape[1], region)
        if incoherent_freq:
            region_bpm = bpm + offsets[idx] + rng.uniform(-3.0, 3.0)
        else:
            region_bpm = bpm
        f0 = region_bpm / 60.0
        if coherent_phase and not incoherent_freq:
            phase = base_phase + rng.normal(0.0, 0.05)  # tiny natural jitter
        else:
            phase = rng.uniform(0.0, 2 * np.pi)
        wave = amplitude * np.sin(2 * np.pi * f0 * t + phase)
        # Green channel carries the strongest photoplethysmographic signal.
        frames[:, mask, 1] += wave[:, None]


def _add_grid(frames: np.ndarray, strength: float, freq: float = 0.30) -> None:
    """Add a high-spatial-frequency grid to every frame.

    ``freq`` near Nyquist (0.5 cyc/px) lands as high-radial-frequency energy — a
    screen moire (``0.30``) or a GAN upsampling checkerboard (``~0.22``) — which
    is exactly what the spectral-artifact detector is tuned to catch.
    """
    size = frames.shape[1]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    grid = np.sin(2 * np.pi * freq * xx) * np.sin(2 * np.pi * freq * yy)
    frames += strength * grid[None, :, :, None]


def _add_moving_highlight(frames: np.ndarray, strength: float) -> None:
    """Add a specular highlight that drifts across the clip.

    A real, curved 3D face shows a moving specular hotspot as micro-motion changes
    the surface normal; a flat print or screen does not. This feeds the reflectance
    consistency cue.
    """
    t_frames, size = frames.shape[0], frames.shape[1]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64) / float(size)
    for i in range(t_frames):
        cx = 0.35 + 0.30 * (i / max(t_frames - 1, 1))
        cy = 0.40 + 0.10 * np.sin(2 * np.pi * i / t_frames)
        spot = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * 0.05**2))
        frames[i] += strength * spot[:, :, None]


def generate_sequence(
    kind: str = "genuine",
    subject_id: str = "subject_00",
    *,
    num_frames: int = 150,
    fps: float = 30.0,
    size: int = 48,
    bpm: float = 72.0,
    seed: int | None = None,
) -> FrameSequence:
    """Generate one synthetic face clip.

    Args:
        kind: One of ``genuine``, ``print``, ``replay``, ``mask``, ``deepfake``.
        subject_id: Identity label; controls the (kind-independent) face texture.
        num_frames: Clip length. ~5 s at 30 fps gives good heart-rate resolution.
        fps: Capture rate.
        size: Square crop resolution. Small keeps the demo fast; the physics hold.
        bpm: Simulated heart rate for clips that carry a pulse.
        seed: Optional override for full reproducibility.

    Returns:
        A :class:`FrameSequence` tagged with ``subject_id``.
    """
    if kind not in ALL_KINDS:
        raise ValueError(f"unknown kind {kind!r}; expected one of {ALL_KINDS}")

    rng = np.random.default_rng(_seed_for(subject_id, kind, seed))
    texture = _identity_texture(subject_id, size)
    frames = np.repeat(texture[None, ...], num_frames, axis=0).astype(np.float64)

    if kind == "genuine":
        _add_regional_pulse(frames, fps, bpm, amplitude=0.020, rng=rng, coherent_phase=True)
        _add_moving_highlight(frames, strength=0.14)
        sensor_noise = 0.010
    elif kind == "print":
        # A printed photo: identity is slightly softened, there is no pulse, and
        # the paper is flat (no moving highlight).
        frames = _box_blur(frames, radius=1)
        frames += rng.normal(0.0, 0.008, size=frames.shape)  # fixed-ish paper grain
        sensor_noise = 0.008
    elif kind == "replay":
        # A face video shown on a screen: it is a *recording* of a real person,
        # so the genuine coherent pulse survives — but the display adds a moire
        # grid and playback flicker. rPPG alone would be fooled; the spectral
        # artifact and the pulse/artifact conflict are what expose it.
        _add_regional_pulse(frames, fps, bpm, amplitude=0.014, rng=rng, coherent_phase=True)
        _add_grid(frames, strength=0.06, freq=0.30)
        flicker = 1.0 + 0.03 * rng.standard_normal(num_frames)
        frames *= flicker[:, None, None, None]
        sensor_noise = 0.012
    elif kind == "mask":
        # A rigid 3D mask: real shading but no blood flow, so no pulse at all.
        _add_moving_highlight(frames, strength=0.03)
        frames *= 0.97  # masks tend to read slightly duller
        sensor_noise = 0.010
    else:  # deepfake
        # A synthesized face: identity looks right, but the per-region pulse beats
        # at inconsistent rates (no single heart) and GAN upsampling leaves a faint
        # high-frequency checkerboard.
        _add_regional_pulse(
            frames, fps, bpm, amplitude=0.012, rng=rng,
            coherent_phase=False, incoherent_freq=True,
        )
        _add_grid(frames, strength=0.05, freq=0.33)
        frames += rng.standard_normal(frames.shape) * 0.015
        sensor_noise = 0.006

    frames += rng.normal(0.0, sensor_noise, size=frames.shape)
    return FrameSequence(frames=np.clip(frames, 0.0, 1.0), fps=fps, subject_id=subject_id)


def _box_blur(frames: np.ndarray, radius: int = 1) -> np.ndarray:
    """Cheap separable box blur over the spatial dims (numpy-only)."""
    if radius < 1:
        return frames
    k = 2 * radius + 1
    out = frames.astype(np.float64)
    # Blur rows then columns via cumulative-sum sliding window.
    for axis in (1, 2):
        csum = np.cumsum(out, axis=axis)
        pad_shape = list(out.shape)
        pad_shape[axis] = 1
        csum = np.concatenate([np.zeros(pad_shape), csum], axis=axis)
        n = out.shape[axis]
        idx = np.arange(n)
        lo = np.clip(idx - radius, 0, n)
        hi = np.clip(idx + radius + 1, 0, n)
        take = lambda a, i: np.take(a, i, axis=axis)  # noqa: E731
        out = (take(csum, hi) - take(csum, lo)) / (hi - lo).reshape(
            [-1 if d == axis else 1 for d in range(out.ndim)]
        )
    return out
