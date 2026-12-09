"""Realistic perturbations, used for (1) turning one computed stick spectrum into
many 'measurement-like' spectra and (2) robustness tests on held-out spectra.

Every augmented copy keeps the group_id of its source spectrum, so copies of
one material entry never end up in both train and test.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .preprocessing import DEFAULT_AXIS, broaden_sticks

SI_PEAK = 520.7  # first-order silicon peak (substrate artefact)


@dataclass
class AugmentConfig:
    fwhm_range: tuple = (4.0, 16.0)          # cm^-1, line width
    freq_scale_range: tuple = (0.99, 1.06)   # computed (PBE-type) frequencies are often a few % low
    shift_range: tuple = (-6.0, 6.0)         # cm^-1, calibration offset
    noise_range: tuple = (0.005, 0.05)       # Gaussian noise std, relative to max
    baseline_range: tuple = (0.0, 0.6)       # amplitude of a smooth background, relative to max
    si_prob: float = 0.3                     # probability of adding a Si substrate peak
    crop_prob: float = 0.3                   # probability of keeping only a random sub-range
    drop_weak_prob: float = 0.3              # drop random weak modes (relative intensity errors)


def smooth_background(axis, rng, amplitude):
    """Fluorescence-like background: random low-order polynomial + broad hump."""
    t = (axis - axis[0]) / np.ptp(axis)
    poly = np.polyval(rng.normal(0, 1, 3), t)
    poly = poly - poly.min()
    hump = np.exp(-0.5 * ((t - rng.uniform(0, 1)) / rng.uniform(0.2, 0.6)) ** 2)
    bg = poly / (poly.max() or 1) + hump
    return amplitude * bg / bg.max()


def synth_from_sticks(freqs, acts, rng, cfg: AugmentConfig | None = None, axis=DEFAULT_AXIS):
    """One random 'measured-looking' spectrum from a computed stick spectrum."""
    cfg = cfg or AugmentConfig()
    freqs = np.asarray(freqs, float)
    acts = np.asarray(acts, float).copy()
    keep = (freqs > 50) & (acts > 0)
    freqs, acts = freqs[keep], acts[keep]
    if freqs.size == 0:
        return axis, np.zeros_like(axis)
    if cfg.drop_weak_prob and rng.random() < cfg.drop_weak_prob:
        acts = acts * rng.lognormal(0, 0.4, acts.size)
    f = freqs * rng.uniform(*cfg.freq_scale_range) + rng.uniform(*cfg.shift_range)
    y = broaden_sticks(f, acts, axis, fwhm=rng.uniform(*cfg.fwhm_range))
    if y.max() <= 0:
        return axis, y
    y = y / y.max()
    if rng.random() < cfg.si_prob:
        y = y + rng.uniform(0.05, 1.0) * broaden_sticks([SI_PEAK], [1.0], axis, fwhm=rng.uniform(4, 8))
    y = y + smooth_background(axis, rng, rng.uniform(*cfg.baseline_range))
    y = y * rng.uniform(0.2, 5.0)  # arbitrary detector counts
    y = y + rng.normal(0, rng.uniform(*cfg.noise_range) * y.max(), y.size)
    if rng.random() < cfg.crop_prob:
        lo = rng.uniform(axis[0], axis[0] + 0.5 * np.ptp(axis))
        hi = rng.uniform(lo + 300, axis[-1] + 300)
        sel = (axis >= lo) & (axis <= hi)
        if sel.sum() > 50:
            return axis[sel], y[sel]
    return axis, y


# ------------------------------------------------------------- robustness ops
def add_noise(y, rel_std, rng):
    return y + rng.normal(0, rel_std * np.max(np.abs(y)), y.size)


def shift_axis(x, delta):
    return np.asarray(x, float) + delta


def scale_intensity(y, factor):
    return np.asarray(y, float) * factor
