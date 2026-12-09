"""Labels, inventory and the model-ready dataset."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .augment import AugmentConfig, synth_from_sticks
from .io import Spectrum
from .preprocessing import DEFAULT_AXIS, PreprocessConfig, SpectrumError, preprocess

# Core classes of the brief. Graphite is a bulk material, so it is not in the 2D
# Materials Cloud database: it needs an experimental or other theoretical source.
TARGETS = {
    "C": "graphene",
    "BN": "h-BN",
    "MoS2": "MoS2",
    "WS2": "WS2",
    "MoSe2": "MoSe2",
    "WSe2": "WSe2",
}
FAMILY = {
    "graphene": "carbon", "graphite": "carbon", "h-BN": "h-BN",
    "MoS2": "TMD", "WS2": "TMD", "MoSe2": "TMD", "WSe2": "TMD", "other": "other",
}


def label_of(formula: str) -> str:
    return TARGETS.get(formula, "other")


def inventory(spectra: list[Spectrum]) -> pd.DataFrame:
    """One row per spectrum with the fields agreed in the Cahier des Charges v2."""
    rows = []
    for s in spectra:
        rows.append({
            "sample_id": s.sample_id, "group_id": s.group_id, "stream": s.stream,
            "source": s.source, "licence": "CC BY 4.0", "material": s.material,
            "label": label_of(s.material), "family": FAMILY[label_of(s.material)],
            "kind": s.kind, "n_points": len(s.x),
            "shift_min": float(np.min(s.x)), "shift_max": float(np.max(s.x)),
            "laser_nm": s.meta.get("laser_nm"), "substrate": s.meta.get("substrate"),
            "layers": s.meta.get("layers"), "natoms_cell": s.meta.get("natoms"),
            "note": s.meta.get("note") or s.meta.get("method"),
        })
    return pd.DataFrame(rows)


def build_theoretical(spectra: list[Spectrum], n_target: int = 40, n_other_entries: int = 300,
                      n_per_other: int = 2, seed: int = 0, cfg: AugmentConfig | None = None,
                      pcfg: PreprocessConfig | None = None):
    """Augmented, preprocessed training set from computed stick spectra.

    Every target entry gives n_target synthetic spectra; a random subset of the
    other materials gives n_per_other each (class 'other'). Returns X, meta-df.
    """
    rng = np.random.default_rng(seed)
    pcfg = pcfg or PreprocessConfig()
    theo = [s for s in spectra if s.stream == "theoretical"]
    targets = [s for s in theo if label_of(s.material) != "other"]
    others = [s for s in theo if label_of(s.material) == "other"]
    others = [others[i] for i in rng.choice(len(others), size=min(n_other_entries, len(others)), replace=False)]
    X, rows = [], []
    for s, k in [(s, n_target) for s in targets] + [(s, n_per_other) for s in others]:
        for j in range(k):
            x, y = synth_from_sticks(s.x, s.y, rng, cfg)
            try:
                p = preprocess(x, y, pcfg)
            except SpectrumError:
                continue
            X.append(p.intensity)
            lab = label_of(s.material)
            rows.append({"sample_id": f"{s.sample_id}_aug{j}", "group_id": s.group_id,
                         "material": s.material, "label": lab, "family": FAMILY[lab],
                         "stream": "theoretical"})
    return np.asarray(X), pd.DataFrame(rows)


def build_experimental(spectra: list[Spectrum], pcfg: PreprocessConfig | None = None):
    pcfg = pcfg or PreprocessConfig()
    X, rows, raws = [], [], []
    for s in spectra:
        if s.stream == "theoretical":
            continue
        try:
            p = preprocess(s.x, s.y, pcfg)
        except SpectrumError:
            continue
        X.append(p.intensity)
        lab = label_of(s.material)
        rows.append({"sample_id": s.sample_id, "group_id": s.group_id, "material": s.material,
                     "label": lab, "family": FAMILY[lab], "stream": s.stream,
                     "shift_min": float(np.min(s.x)), "shift_max": float(np.max(s.x))})
    return np.asarray(X), pd.DataFrame(rows)


def axis():
    return DEFAULT_AXIS
