"""Physically meaningful features computed from a preprocessed spectrum on the common axis.

`PeakBinFeatures` is a scikit-learn transformer: spectrum (n_points) ->
[max relative peak height per Raman-shift bin] + [positions/widths of the
3 strongest peaks] + [coverage of the axis]. It uses scipy peak finding (no
curve fitting) so it is fast enough for thousands of spectra.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, peak_widths
from sklearn.base import BaseEstimator, TransformerMixin

from .preprocessing import DEFAULT_AXIS

BIN_EDGES = np.concatenate([np.arange(100, 600, 15), np.arange(600, 1800, 30), np.arange(1800, 3201, 60)])


def spectrum_peaks(y, axis=DEFAULT_AXIS, prominence=0.04):
    step = float(np.median(np.diff(axis)))
    idx, props = find_peaks(y, prominence=prominence, distance=max(1, int(8 / step)))
    if idx.size == 0:
        return np.array([]), np.array([]), np.array([])
    w = peak_widths(y, idx, rel_height=0.5)[0] * step
    return axis[idx], y[idx], w


def peak_features(y, axis=DEFAULT_AXIS, edges=BIN_EDGES, n_strong=3):
    pos, h, w = spectrum_peaks(y, axis)
    bins = np.zeros(len(edges) - 1)
    if pos.size:
        k = np.searchsorted(edges, pos) - 1
        ok = (k >= 0) & (k < bins.size)
        np.maximum.at(bins, k[ok], h[ok] / h.max())
    strong = np.zeros(3 * n_strong)
    if pos.size:
        o = np.argsort(h)[::-1][:n_strong]
        o = o[np.argsort(pos[o])]
        for j, i in enumerate(o):
            strong[3 * j: 3 * j + 3] = (pos[i] / 1000.0, w[i] / 100.0, h[i] / h.max())
    covered = np.array([np.mean(y != 0)])
    return np.concatenate([bins, strong, covered])


class PeakBinFeatures(BaseEstimator, TransformerMixin):
    def __init__(self, prominence: float = 0.04):
        self.prominence = prominence

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return np.vstack([peak_features(np.asarray(x)) for x in X])

    def get_feature_names_out(self, input_features=None):
        names = [f"bin_{int(a)}-{int(b)}" for a, b in zip(BIN_EDGES[:-1], BIN_EDGES[1:])]
        for j in range(3):
            names += [f"peak{j + 1}_pos_k", f"peak{j + 1}_fwhm_h", f"peak{j + 1}_relheight"]
        return np.array(names + ["axis_coverage"])
