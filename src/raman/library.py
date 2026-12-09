"""Reference-library matching: compare a spectrum with every computed spectrum.

This needs only one reference per material (unlike a classifier), so it covers
all 3,500 Materials Cloud entries. Score = cosine similarity on the part of the
axis the query actually covers, maximised over a small frequency-scale factor
to absorb the systematic offset between computed and measured frequencies.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io import Spectrum
from .preprocessing import DEFAULT_AXIS, broaden_sticks, normalize


class Library:
    def __init__(self, spectra: list[Spectrum], fwhm: float = 8.0, axis=DEFAULT_AXIS):
        self.axis = np.asarray(axis, float)
        self.fwhm = fwhm
        refs = [s for s in spectra if s.kind == "sticks"]
        mats = []
        for s in refs:
            keep = s.x > 50
            mats.append(normalize(broaden_sticks(s.x[keep], s.y[keep], self.axis, fwhm)))
        self.R = np.nan_to_num(np.asarray(mats))
        self.meta = pd.DataFrame({"sample_id": [s.sample_id for s in refs],
                                  "material": [s.material for s in refs],
                                  "natoms": [s.meta.get("natoms") for s in refs]})

    def match(self, y, covered=None, scales=np.arange(0.96, 1.081, 0.005), top: int = 5) -> pd.DataFrame:
        """y: preprocessed intensity on self.axis (covered = mask of measured points).
        The query axis is divided by each scale factor (equivalent to scaling the
        reference frequencies by that factor)."""
        y = np.asarray(y, float)
        covered = np.ones_like(y, bool) if covered is None else covered
        best = np.full(len(self.R), -1.0)
        best_s = np.ones(len(self.R))
        for s in scales:
            # reference frequency f * s should match query frequency -> sample query at axis * s
            q = np.interp(self.axis * s, self.axis, np.where(covered, y, 0.0), left=0, right=0)
            m = np.interp(self.axis * s, self.axis, covered.astype(float), left=0, right=0) > 0.5
            if m.sum() < 20:
                continue
            Rm = self.R[:, m]
            qm = q[m]
            num = Rm @ qm
            den = np.linalg.norm(Rm, axis=1) * (np.linalg.norm(qm) or 1)
            sim = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
            better = sim > best
            best[better], best_s[better] = sim[better], s
        order = np.argsort(best)[::-1][:top]
        out = self.meta.iloc[order].copy()
        out["similarity"] = best[order]
        out["freq_scale"] = best_s[order]
        return out.reset_index(drop=True)
