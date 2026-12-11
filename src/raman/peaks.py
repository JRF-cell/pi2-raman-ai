"""Peak detection, Lorentzian fitting and physical features (incl. carbon D/G, 2D/G)."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import curve_fit
from scipy.signal import find_peaks, peak_widths

from .preprocessing import lorentzian


@dataclass
class Peak:
    center: float       # cm^-1
    fwhm: float         # cm^-1
    height: float       # same unit as the input intensity
    area: float
    fit_ok: bool        # False if the Lorentzian fit failed / is implausible

    def as_dict(self):
        return asdict(self)


def detect_peaks(x, y, prominence: float = 0.03, min_distance_cm: float = 8.0, max_peaks: int = 15):
    """Find peaks on a (preferably baseline-corrected, normalised) spectrum.

    prominence is relative to the maximum intensity.
    Returns indices sorted by decreasing height.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    step = np.median(np.diff(x))
    dist = max(1, int(round(min_distance_cm / step)))
    idx, props = find_peaks(y, prominence=prominence * np.max(y), distance=dist)
    order = np.argsort(y[idx])[::-1][:max_peaks]
    return idx[order]


def fit_peak(x, y, i, window_cm: float = 30.0) -> Peak:
    """Fit one Lorentzian (+ constant offset) around index i."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    step = np.median(np.diff(x))
    w0 = peak_widths(y, [i], rel_height=0.5)[0][0] * step
    w0 = float(np.clip(w0, 2 * step, 200))
    sel = np.abs(x - x[i]) <= max(window_cm, 2 * w0)
    xs, ys = x[sel], y[sel]
    p0 = [x[i], w0, y[i], 0.0]

    def model(xx, c, w, h, b):
        return lorentzian(xx, c, w, h) + b

    try:
        (c, w, h, b), _ = curve_fit(
            model, xs, ys, p0=p0,
            bounds=([xs[0], step, 0, -np.inf], [xs[-1], 500, np.inf, np.inf]),
            maxfev=5000,
        )
        ok = abs(c - x[i]) < max(10, w0) and w < 300
    except (RuntimeError, ValueError):
        c, w, h, ok = x[i], w0, y[i], False
    area = np.pi * h * w / 2.0  # analytic area of a Lorentzian
    return Peak(float(c), float(abs(w)), float(h), float(area), bool(ok))


def extract_peaks(x, y, merge_cm: float = 2.0, **kw) -> list[Peak]:
    """Detect then fit peaks. Two detections whose fits converge to (almost) the same
    centre (< merge_cm apart) describe one band: keep the better fit, then the higher one."""
    idx = detect_peaks(x, y, **kw)
    peaks = sorted((fit_peak(x, y, i) for i in idx), key=lambda p: p.center)
    out: list[Peak] = []
    for p in peaks:
        if out and abs(p.center - out[-1].center) < merge_cm:
            q = out[-1]
            if (p.fit_ok, p.height) > (q.fit_ok, q.height):
                out[-1] = p
            continue
        out.append(p)
    return out


# ---------------------------------------------------------------- carbon
CARBON_BANDS = {"D": (1300, 1400), "G": (1540, 1620), "2D": (2600, 2760)}


MIN_CARBON_FWHM = 8.0  # cm^-1: narrower 'bands' are noise or cosmic-ray residues


def _band(peaks, lo, hi, min_fwhm=MIN_CARBON_FWHM, min_height=0.02):
    cands = [p for p in peaks if lo <= p.center <= hi and p.fwhm >= min_fwhm and p.height >= min_height]
    return max(cands, key=lambda p: p.height) if cands else None


def carbon_indicators(peaks: list[Peak], laser_nm: float | None = None) -> dict:
    """D/G and 2D/G height ratios + widths for graphene/graphite spectra.

    These are *indicators* of disorder, not a certified quality grade: I(D)/I(G)
    depends on excitation wavelength and is non-monotonic with defect density
    (Cancado et al., 2011). A missing D band only means no detected disorder.
    """
    d, g, d2 = (_band(peaks, *CARBON_BANDS[k]) for k in ("D", "G", "2D"))
    out = {
        "has_D": d is not None, "has_G": g is not None, "has_2D": d2 is not None,
        "G_pos": g.center if g else np.nan, "G_fwhm": g.fwhm if g else np.nan,
        "2D_pos": d2.center if d2 else np.nan, "2D_fwhm": d2.fwhm if d2 else np.nan,
        "ID_IG": (d.height / g.height) if (d and g) else (0.0 if g else np.nan),
        "I2D_IG": (d2.height / g.height) if (d2 and g) else np.nan,
        "laser_nm": laser_nm,
    }
    if g is None:
        out["comment"] = "No G band found: not a carbon spectrum or out of range."
    elif not out["has_D"]:
        out["comment"] = "No D band detected: no sign of disorder at this sensitivity."
    else:
        r = out["ID_IG"]
        level = "low" if r < 0.2 else "moderate" if r < 1.0 else "high"
        out["comment"] = (f"I(D)/I(G) = {r:.2f}: {level} disorder signal "
                          "(depends on laser wavelength; check G width to tell stage 1 from stage 2).")
    if d2 is not None and g is not None and not np.isnan(out["I2D_IG"]):
        # Exfoliated monolayer: single sharp 2D (FWHM ~25-35) with I(2D)/I(G) > ~2. CVD/transferred
        # monolayers are often broader; bilayers/few layers have broader, weaker 2D. A hint, not a count.
        r2, w2 = out["I2D_IG"], d2.fwhm
        if r2 > 1.5 and w2 < 40:
            out["layers_hint"] = "monolayer-like (sharp, intense 2D)"
        elif r2 > 1.0 and w2 < 55:
            out["layers_hint"] = "ambiguous: broadened monolayer or few layers (check 2D line shape)"
        else:
            out["layers_hint"] = "multilayer/graphite-like"
    return out


# ---------------------------------------------------------------- MoS2
MOS2_BANDS = {"E2g": (375.0, 392.0), "A1g": (397.0, 412.0)}
# Spacing A1g - E2g (cm^-1) grows with the number of layers: ~18-19 for a monolayer, ~21-22 for
# a bilayer, ~25 for bulk (Lee et al., ACS Nano 4, 2695, 2010). Upper bounds of each hint below.
MOS2_DELTA_MONOLAYER = 20.5
MOS2_DELTA_BILAYER = 22.5


def mos2_indicators(peaks: list[Peak], min_height: float = 0.05) -> dict:
    """E2g/A1g positions and their spacing, with a layer-number hint, for MoS2 spectra.

    A *hint*, not a layer count: strain, doping and the substrate shift both modes by
    1-2 cm^-1, so a borderline spacing needs an optical contrast or AFM check. The thresholds
    hold for naturally stacked (2H) layers: a twisted bilayer couples more weakly and can give
    a spacing between the monolayer and bilayer values (Zenodo 17311728 has 1L, 2H-2L and
    twisted 2L regions).
    """
    e, a = (_band(peaks, *MOS2_BANDS[k], min_fwhm=0.0, min_height=min_height) for k in ("E2g", "A1g"))
    out = {
        "has_E2g": e is not None, "has_A1g": a is not None,
        "E2g_pos": e.center if e else np.nan, "A1g_pos": a.center if a else np.nan,
        "E2g_fwhm": e.fwhm if e else np.nan, "A1g_fwhm": a.fwhm if a else np.nan,
        "delta": (a.center - e.center) if (e and a) else np.nan,
        "IA1g_IE2g": (a.height / e.height) if (e and a) else np.nan,
    }
    if e is None or a is None:
        out["comment"] = "E2g and A1g not both found: not a MoS2 spectrum or out of range."
        return out
    d = out["delta"]
    hint = ("monolayer-like" if d <= MOS2_DELTA_MONOLAYER
            else "bilayer-like" if d <= MOS2_DELTA_BILAYER else "few-layer/bulk-like")
    out["layers_hint"] = hint
    out["comment"] = (f"A1g - E2g = {d:.1f} cm-1: {hint} "
                      "(strain, doping and substrate shift the modes; confirm with contrast or AFM).")
    return out


# ---------------------------------------------------------------- features
def peak_feature_vector(peaks: list[Peak], n: int = 6) -> np.ndarray:
    """Fixed-length vector from the n strongest peaks: (center, fwhm, rel_height) each,
    sorted by position, zero-padded. Used by the 'peak features' models."""
    strongest = sorted(peaks, key=lambda p: p.height, reverse=True)[:n]
    strongest = sorted(strongest, key=lambda p: p.center)
    hmax = max((p.height for p in strongest), default=1.0) or 1.0
    v = np.zeros(3 * n)
    for k, p in enumerate(strongest):
        v[3 * k: 3 * k + 3] = (p.center, p.fwhm, p.height / hmax)
    return v


def binned_peak_features(peaks: list[Peak], edges=None) -> np.ndarray:
    """Permutation-free alternative: max relative peak height in fixed Raman-shift bins.
    Robust to a different number of detected peaks."""
    if edges is None:
        edges = np.concatenate([np.arange(100, 600, 20), np.arange(600, 1800, 40), np.arange(1800, 3201, 100)])
    hmax = max((p.height for p in peaks), default=1.0) or 1.0
    v = np.zeros(len(edges) - 1)
    for p in peaks:
        k = np.searchsorted(edges, p.center) - 1
        if 0 <= k < v.size:
            v[k] = max(v[k], p.height / hmax)
    return v
