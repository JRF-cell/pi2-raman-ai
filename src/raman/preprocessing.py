"""Spectral preprocessing: validation, baseline, smoothing, normalisation, resampling.

All functions take/return plain numpy arrays so they can be reused by the
pipeline, the notebooks and the web application.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.signal import savgol_filter
from scipy.sparse.linalg import spsolve

# Default common Raman-shift axis (cm^-1). Covers TMD modes (~100-450),
# h-BN (~1366), carbon D/G (~1350/1580) and 2D (~2700).
DEFAULT_AXIS = np.arange(100.0, 3200.0 + 1e-9, 2.0)

# np.trapezoid exists from NumPy 2.0; np.trapz is its name in NumPy 1.x (requirements allow >=1.26).
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


class SpectrumError(ValueError):
    """Raised when an input spectrum cannot be used."""


def validate(shift, intensity, min_points: int = 20):
    """Check and clean a raw spectrum.

    - converts to float arrays, drops NaN/inf rows
    - sorts by Raman shift, averages duplicated shift values
    - rejects too-short or constant spectra
    Returns (shift, intensity) as sorted float arrays.
    """
    x = np.asarray(shift, dtype=float).ravel()
    y = np.asarray(intensity, dtype=float).ravel()
    if x.shape != y.shape:
        raise SpectrumError("shift and intensity have different lengths")
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < min_points:
        raise SpectrumError(f"only {x.size} valid points (need >= {min_points})")
    order = np.argsort(x, kind="stable")
    x, y = x[order], y[order]
    ux, inv = np.unique(x, return_inverse=True)
    if ux.size != x.size:
        y = np.bincount(inv, weights=y) / np.bincount(inv)
        x = ux
    if np.ptp(y) == 0:
        raise SpectrumError("intensity is constant")
    return x, y


def despike(y, window: int = 5, threshold: float = 6.0):
    """Remove cosmic-ray spikes: points far above a running median (robust z-score
    on the first difference) are replaced by the median. Real Raman peaks are a few
    points wide and are kept; single-point spikes are removed."""
    from scipy.ndimage import median_filter
    y = np.asarray(y, float)
    med = median_filter(y, size=window, mode="nearest")
    r = y - med
    mad = np.median(np.abs(r - np.median(r))) * 1.4826 or 1e-12
    spikes = r / mad > threshold
    # a spike is narrow: its neighbours are not also far above the median
    narrow = spikes & ~(np.roll(spikes, 1) & np.roll(spikes, -1))
    out = y.copy()
    out[narrow] = med[narrow]
    return out, int(narrow.sum())


def baseline_als(y, lam: float = 1e5, p: float = 0.01, n_iter: int = 10):
    """Asymmetric least squares baseline (Eilers & Boelens, 2005).

    lam: smoothness (larger = stiffer baseline); p: asymmetry (small = baseline
    stays under the peaks).
    """
    y = np.asarray(y, dtype=float)
    n = y.size
    d = sparse.diags([1.0, -2.0, 1.0], [0, -1, -2], shape=(n, n - 2))
    penalty = lam * d.dot(d.T)
    w = np.ones(n)
    z = y
    for _ in range(n_iter):
        wm = sparse.spdiags(w, 0, n, n)
        z = spsolve(sparse.csc_matrix(wm + penalty), w * y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def smooth(y, window: int = 11, polyorder: int = 3):
    """Savitzky-Golay smoothing (keeps peak positions and heights better than a moving average)."""
    y = np.asarray(y, dtype=float)
    window = min(window, y.size - (1 - y.size % 2))
    if window <= polyorder:
        return y
    if window % 2 == 0:
        window -= 1
    return savgol_filter(y, window, polyorder)


def normalize(y, method: str = "max"):
    """Scale intensities. 'max' -> peak = 1, 'area' -> unit area, 'snv' -> zero mean, unit std."""
    y = np.asarray(y, dtype=float)
    if method == "max":
        m = np.max(np.abs(y))
        return y / m if m > 0 else y
    if method == "area":
        a = _trapezoid(np.abs(y))
        return y / a if a > 0 else y
    if method == "snv":
        s = y.std()
        return (y - y.mean()) / s if s > 0 else y - y.mean()
    raise ValueError(f"unknown normalisation '{method}'")


def resample(x, y, axis=DEFAULT_AXIS):
    """Linear interpolation onto a common axis.

    Points of the axis outside the measured range are set to 0 (no
    extrapolation) and reported in the returned mask.
    """
    axis = np.asarray(axis, dtype=float)
    inside = (axis >= x[0]) & (axis <= x[-1])
    out = np.zeros_like(axis)
    out[inside] = np.interp(axis[inside], x, y)
    return out, inside


def lorentzian(x, center, fwhm, height):
    hw = fwhm / 2.0
    return height * hw**2 / ((x - center) ** 2 + hw**2)


def broaden_sticks(freqs, activities, axis=DEFAULT_AXIS, fwhm: float = 8.0, shape: str = "lorentzian"):
    """Turn a computed 'stick' spectrum (mode frequency, Raman activity) into a continuous one.

    One documented line shape and width is used for every computed spectrum so
    the model does not learn each database's broadening choice.
    """
    axis = np.asarray(axis, dtype=float)
    out = np.zeros_like(axis)
    for f, a in zip(freqs, activities):
        if f <= 0 or a <= 0:  # acoustic modes (~0 cm^-1) and inactive modes
            continue
        if shape == "lorentzian":
            out += lorentzian(axis, f, fwhm, a)
        elif shape == "gaussian":
            sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
            out += a * np.exp(-0.5 * ((axis - f) / sigma) ** 2)
        else:
            raise ValueError(shape)
    return out


@dataclass
class PreprocessConfig:
    axis: np.ndarray = field(default_factory=lambda: DEFAULT_AXIS.copy())
    baseline: bool = True
    als_lam: float = 1e5
    als_p: float = 0.01
    smooth_window: int = 11
    smooth_poly: int = 3
    norm: str = "max"
    despike: bool = True


@dataclass
class Processed:
    axis: np.ndarray
    intensity: np.ndarray
    covered: np.ndarray  # mask: axis points inside the measured range
    raw_x: np.ndarray
    raw_y: np.ndarray
    baseline: np.ndarray | None
    n_spikes: int = 0


def preprocess(shift, intensity, cfg: PreprocessConfig | None = None) -> Processed:
    """Full chain: validate -> baseline -> smooth -> clip negatives -> resample -> normalise."""
    cfg = cfg or PreprocessConfig()
    x, y = validate(shift, intensity)
    n_spikes = 0
    if cfg.despike:
        y, n_spikes = despike(y)
    # ALS stiffness depends on the number of points per cm^-1: scale lam so the
    # baseline behaves the same for a 0.3 cm^-1 or a 2 cm^-1 grid (lam ~ step^-4).
    step = float(np.median(np.diff(x)))
    lam = cfg.als_lam * (2.0 / step) ** 4 if step > 0 else cfg.als_lam
    base = baseline_als(y, lam, cfg.als_p) if cfg.baseline else None
    yc = y - base if base is not None else y.copy()
    yc = smooth(yc, cfg.smooth_window, cfg.smooth_poly)
    yc = np.clip(yc, 0, None)
    yr, covered = resample(x, yc, cfg.axis)
    if not covered.any():
        raise SpectrumError("spectrum does not overlap the common Raman-shift axis")
    yr = normalize(yr, cfg.norm)
    return Processed(cfg.axis, yr, covered, x, y, base, n_spikes)
