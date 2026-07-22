"""Remote photoplethysmography (rPPG): recover a heartbeat from skin colour.

Every heartbeat pushes blood through the face and subtly changes how much light
the skin absorbs — a fraction of a percent, invisible to the eye but measurable
in the green channel over time. FaceSentry extracts this pulse from three
well-separated regions (forehead, both cheeks) and asks two questions:

* **Strength** — is there a clear peak in the plausible heart-rate band
  (0.7–4 Hz, i.e. 42–240 bpm)? A live face has one; a print or mask does not.
* **Coherence** — do the three regions agree on the *same* heart rate and phase?
  One heart drives them all, so a genuine pulse is coherent. A replayed video or
  a deepfake, where any apparent pulse is a playback/synthesis artefact, tends to
  be region-*incoherent* even when a peak exists.

Coherence is what makes this robust: an attacker can add a flicker that looks
like a pulse, but making it physically consistent across the whole face is far
harder. This multi-region agreement check is the heart of the novel technique
(see ``docs/facesentry/novel-techniques.md``).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np

from .types import DEFAULT_REGIONS, FrameSequence

# Plausible human heart-rate band in Hz (42–240 bpm).
HR_BAND_HZ: Tuple[float, float] = (0.7, 4.0)


def _region_green_series(clip: FrameSequence) -> Dict[str, np.ndarray]:
    """Spatially-averaged green channel per region -> one time series each."""
    series: Dict[str, np.ndarray] = {}
    for name, region in DEFAULT_REGIONS.items():
        pixels = clip.region_pixels(region)  # (T, n, 3)
        series[name] = pixels[:, :, 1].mean(axis=1)  # green channel
    return series


def _detrend(signal: np.ndarray) -> np.ndarray:
    """Remove slow drift (lighting, motion) via a linear fit, then zero-mean."""
    n = len(signal)
    t = np.arange(n)
    a, b = np.polyfit(t, signal, 1)
    return signal - (a * t + b)


def _band_indices(freqs: np.ndarray) -> np.ndarray:
    lo, hi = HR_BAND_HZ
    return np.where((freqs >= lo) & (freqs <= hi))[0]


def _rfft(signal: np.ndarray, fps: float):
    sig = _detrend(signal) * np.hanning(len(signal))
    spectrum = np.fft.rfft(sig)
    freqs = np.fft.rfftfreq(len(signal), d=1.0 / fps)
    return spectrum, freqs


def pulse_strength(signal: np.ndarray, fps: float) -> Tuple[float, float]:
    """Spectral SNR of the pulse and the estimated heart rate.

    Returns ``(strength, bpm)`` where ``strength`` in ``[0, 1]`` is the share of
    in-band power captured by the dominant peak (plus its immediate neighbours),
    and ``bpm`` is that peak's frequency in beats per minute.
    """
    spectrum, freqs = _rfft(signal, fps)
    power = np.abs(spectrum) ** 2
    band = _band_indices(freqs)
    if band.size == 0 or power[band].sum() <= 0:
        return 0.0, 0.0
    band_power = power[band]
    peak_local = int(np.argmax(band_power))
    peak = band[peak_local]
    # Peak + neighbours vs total in-band energy = how concentrated the pulse is.
    lo = max(peak_local - 1, 0)
    hi = min(peak_local + 2, len(band_power))
    strength = band_power[lo:hi].sum() / (band_power.sum() + 1e-12)
    bpm = float(freqs[peak] * 60.0)
    return float(np.clip(strength, 0.0, 1.0)), bpm


def _dominant_freq_and_phase(signal: np.ndarray, fps: float) -> Tuple[float, float, float]:
    """Return ``(freq_hz, phase_rad, in_band_power)`` at the dominant in-band peak."""
    spectrum, freqs = _rfft(signal, fps)
    power = np.abs(spectrum) ** 2
    band = _band_indices(freqs)
    if band.size == 0:
        return 0.0, 0.0, 0.0
    peak = band[int(np.argmax(power[band]))]
    return float(freqs[peak]), float(np.angle(spectrum[peak])), float(power[band].sum())


def pulse_coherence(series: Dict[str, np.ndarray], fps: float) -> float:
    """Cross-region agreement of the pulse, in ``[0, 1]``.

    Combines two sub-checks:

    * **Frequency agreement** — how tightly the regions' dominant heart rates
      cluster. Genuine pulses land on the same bpm; incoherent ones scatter.
    * **Phase alignment** — the phase-locking value across regions at the shared
      rate. A single heart yields near-constant phase offsets; independent
      artefacts do not.
    """
    names = list(series.keys())
    if len(names) < 2:
        return 0.0

    freqs, phases, powers = [], [], []
    for name in names:
        f, ph, p = _dominant_freq_and_phase(series[name], fps)
        freqs.append(f)
        phases.append(ph)
        powers.append(p)
    freqs = np.array(freqs)
    phases = np.array(phases)
    powers = np.array(powers)

    if np.all(powers <= 0):
        return 0.0

    # Frequency agreement: spread of dominant rates, normalised by the HR band.
    # One real heart drives every region to the *same* rate, so this is the more
    # reliable half of coherence; the phase-locking value from only three regions
    # is noisier, so we lean on frequency agreement.
    band_width = HR_BAND_HZ[1] - HR_BAND_HZ[0]
    freq_spread = float(np.std(freqs)) / band_width
    freq_agreement = float(np.exp(-8.0 * freq_spread))  # 1 when all equal

    # Phase alignment: phase-locking value (resultant length of unit phasors).
    plv = float(np.abs(np.mean(np.exp(1j * phases))))

    return float(np.clip(0.6 * freq_agreement + 0.4 * plv, 0.0, 1.0))


def analyze_pulse(clip: FrameSequence) -> Tuple[float, float, float]:
    """Convenience wrapper: ``(strength, coherence, dominant_bpm)`` for a clip.

    Strength is averaged across regions (a live pulse is present everywhere);
    the reported bpm is taken from the strongest region.
    """
    series = _region_green_series(clip)
    strengths, bpms = [], []
    for sig in series.values():
        s, bpm = pulse_strength(sig, clip.fps)
        strengths.append(s)
        bpms.append(bpm)
    coherence = pulse_coherence(series, clip.fps)
    best = int(np.argmax(strengths))
    return float(np.mean(strengths)), coherence, float(bpms[best])
