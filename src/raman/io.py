"""Loaders for the data sources used in the project.

Every loader returns `Spectrum` objects with the same fields, so the rest of the
pipeline does not care where a spectrum comes from.
"""
from __future__ import annotations

import re
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"


@dataclass
class Spectrum:
    x: np.ndarray                 # Raman shift (cm^-1) or mode frequencies for stick spectra
    y: np.ndarray                 # intensity / Raman activity
    material: str                 # formula as given by the source (e.g. MoS2)
    stream: str                   # "theoretical" | "experimental" | "digitized"
    source: str                   # dataset id
    group_id: str                 # physical sample / source entry -> used for the split
    sample_id: str                # unique id of this spectrum
    kind: str = "continuous"      # "continuous" | "sticks"
    meta: dict = field(default_factory=dict)


# ------------------------------------------------------------------ CSV upload
def read_two_column(path_or_buffer) -> tuple[np.ndarray, np.ndarray]:
    """Read a user spectrum: two numeric columns (shift, intensity).

    Accepts comma/semicolon/tab/space separators and an optional header line.
    """
    df = pd.read_csv(path_or_buffer, sep=None, engine="python", header=None, comment="#")
    df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    df = df.dropna(axis=1, how="all")
    if df.shape[1] < 2:
        raise ValueError("expected at least two numeric columns: Raman shift, intensity")
    df = df.iloc[:, :2].dropna()
    return df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)


# ------------------------------------------------------------ Materials Cloud
MC_DIR = RAW / "materialscloud_bq-vp" / "extracted" / "data"


def load_materialscloud(data_dir: Path = MC_DIR) -> list[Spectrum]:
    """Li et al. (2024), Materials Cloud doi:10.24435/materialscloud:bq-vp, CC BY 4.0.

    One folder `<id>_<formula>` per 2D material, `raman.dat` = (frequency cm^-1,
    Raman activity A^4/amu): a stick spectrum, broadened later.
    """
    out = []
    for d in sorted(Path(data_dir).iterdir()):
        f = d / "raman.dat"
        if not f.is_file():
            continue
        uid, formula = d.name.split("_", 1)
        arr = np.loadtxt(f, ndmin=2)
        if arr.size == 0:
            continue
        natoms = _poscar_natoms(d / "POSCAR")
        out.append(Spectrum(
            x=arr[:, 0], y=arr[:, 1], material=formula, stream="theoretical",
            source="materialscloud_bq-vp", group_id=f"mc_{uid}", sample_id=f"mc_{uid}",
            kind="sticks", meta={"natoms": natoms, "method": "DFPT all-electron (FHI-aims)"},
        ))
    return out


def _poscar_natoms(p: Path):
    try:
        lines = p.read_text().splitlines()
        return int(sum(int(v) for v in lines[6].split()))
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------- LabSpec6 (.l6m)
def read_l6m(path: Path):
    """Best-effort reader for HORIBA LabSpec6 map files (.l6m).

    The format is proprietary and undocumented. Heuristic used here (checked on
    the Zenodo 17311728 files, where the mean spectrum shows the expected MoS2
    E2g ~383 and A1g ~405 cm^-1 modes):
      - the spectral axis is the longest strictly increasing float32 run;
      - the spectra are stored as one contiguous float32 block of
        n_spectra x n_points that ends at the first non-numeric marker before
        that block.
    Returns (axis, spectra[n_spectra, n_points]). Flag these spectra as
    'reverse-engineered format' in the inventory.
    """
    b = Path(path).read_bytes()
    best = (0, 0, 0)  # (run length, start, byte offset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for off in range(4):  # records are not always 4-byte aligned
            a = np.frombuffer(b[off: off + (len(b) - off) // 4 * 4], dtype="<f4")
            good = np.isfinite(a) & (np.abs(a) < 1e7) & ((np.abs(a) > 1e-30) | (a == 0))
            d = np.diff(a)
            pos = good & (a > 1e-3)
            inc = np.concatenate([[False], pos[:-1] & pos[1:] & (d > 0) & (d < 20), [False]])
            edges = np.flatnonzero(np.diff(inc.astype(np.int8)))
            for st, en in zip(edges[::2], edges[1::2]):
                if en - st > best[0]:
                    best = (en - st, st, off)
        off = best[2]
        a = np.frombuffer(b[off: off + (len(b) - off) // 4 * 4], dtype="<f4")
        good = np.isfinite(a) & (np.abs(a) < 1e7) & ((np.abs(a) > 1e-30) | (a == 0))
    # longest increasing run = axis
    n = best[0] + 1
    s = best[1]
    axis = a[s: s + n].astype(float)
    axis_byte = s * 4 + off
    # biggest contiguous numeric run located before the axis (any byte alignment)
    blk = (0, 0, 0)  # (length in floats, end index, offset)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for o in range(4):
            a2 = np.frombuffer(b[o: o + (len(b) - o) // 4 * 4], dtype="<f4")
            g2 = np.isfinite(a2) & (np.abs(a2) < 1e7) & ((np.abs(a2) > 1e-30) | (a2 == 0))
            g2 = np.concatenate([[False], g2, [False]])
            e = np.flatnonzero(np.diff(g2.astype(np.int8)))
            for st, en in zip(e[::2], e[1::2]):
                if en * 4 + o <= axis_byte and en - st > blk[0]:
                    blk = (en - st, en, o)
    m = blk[0] // n
    if m < 1:
        raise ValueError(f"no spectra block found in {path}")
    o = blk[2]
    a2 = np.frombuffer(b[o: o + (len(b) - o) // 4 * 4], dtype="<f4")
    block = a2[blk[1] - m * n: blk[1]].reshape(m, n).astype(float)
    return axis, block


ZEN_DIR = RAW / "zenodo_17311728" / "extracted" / "Raw Maps"


def load_zenodo_mos2(raw_dir: Path = ZEN_DIR, min_a1g_counts: float = 20.0) -> list[Spectrum]:
    """Kurtash et al., Zenodo 17311728 (CC BY 4.0): CVD MoS2 on SiO2/Si, 532 nm, LabRAM.

    Only Raman maps ('-R-' in the name; '-PL-' maps are photoluminescence).
    Pixels off the flake are dropped: we keep spectra whose signal near the A1g
    mode (395-415 cm^-1) is at least `min_a1g_counts` above the local median.
    group_id = device position (p1, p3...), so all pixels and bias conditions of
    one device stay in the same partition.
    """
    out = []
    for f in sorted(Path(raw_dir).glob("*.l6m")):
        if "-R-" not in f.name:
            continue
        axis, block = read_l6m(f)
        pos = re.search(r"Chip(\d+)-(p\d+)", f.name)
        device = f"chip{pos.group(1)}_{pos.group(2)}" if pos else f.stem[:20]
        vgs = re.search(r"Vgs(-?\d+)", f.name)
        win = (axis > 395) & (axis < 415)
        for k, y in enumerate(block):
            signal = y[win].max() - np.median(y)
            if signal < min_a1g_counts:
                continue
            out.append(Spectrum(
                x=axis, y=y, material="MoS2", stream="experimental",
                source="zenodo_17311728", group_id=f"zen_{device}",
                sample_id=f"zen_{device}_{f.stem[-12:]}_{k}",
                meta={"laser_nm": 532, "substrate": "SiO2/Si", "Vgs": vgs.group(1) if vgs else None,
                      "layers": "1L/2L/twisted 2L (map, mixed)", "file": f.name,
                      "note": "LabSpec6 format read by heuristic"},
            ))
    return out


# ------------------------------------------------- extra open experimental data
def _read_xy_text(path: Path):
    """Two numeric columns, any separator, header lines skipped."""
    rows = []
    for line in Path(path).read_text(errors="ignore").splitlines():
        parts = re.split(r"[\s,;]+", line.strip())
        if len(parts) < 2:
            continue
        try:
            rows.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    a = np.asarray(rows, float)
    return (a[:, 0], a[:, 1]) if len(a) else (np.array([]), np.array([]))


def _xlsx_pairs(path: Path, min_rows: int = 100):
    """Spectra stored as (x, y) column pairs separated by empty columns (one sheet per panel)."""
    out = []
    for sheet, df in pd.read_excel(path, sheet_name=None, header=None).items():
        df = df.apply(pd.to_numeric, errors="coerce")
        cols = list(df.columns)
        for i in range(len(cols) - 1):
            x, y = df[cols[i]], df[cols[i + 1]]
            ok = x.notna() & y.notna()
            if ok.sum() < min_rows:
                continue
            xv, yv = x[ok].to_numpy(float), y[ok].to_numpy(float)
            if xv.min() < 50 or not (np.all(np.diff(xv) > 0) or np.all(np.diff(xv) < 0)):
                continue
            if i > 0 and df[cols[i - 1]].notna().sum() >= min_rows:
                continue  # this column is the y of the previous pair
            out.append((sheet, i, xv, yv))
    return out


# record id -> (material label, description, laser nm, substrate)
EXTRA = {
    "21321257": ("graphene", "graphene sensor, WITec alpha300 R, bias-dependent averages", None, "device"),
    "3597385": ("graphene", "LIFT-printed graphene, Raman map", None, "SiO2/Si"),
    "20081556": ("graphene", "graphene grown on Ni-Au by pulsed laser ablation", None, "Ni-Au"),
    "21785768": ("WS2", "WS2 powder catalyst, pure and Rh-loaded", None, "powder"),
    "22819683": ("WSe2", "WSe2 flakes under strain (figure source data)", None, None),
    "14844501": ("WSe2", "WSe2 powder (VSCHT, inVia, 532 nm)", 532, "Si wafer"),
    "17085707": ("WSe2", "WSe2 nanoflowers (VSCHT, inVia, 532 nm)", 532, "Si wafer"),
    "5866629": ("MoS2", "MoS2 monolayer flake and pyramid", None, None),
    "7799200": ("h-BN", "h-BN flake (WITec map, batch 23) + single spectrum", None, None),
}
# files that are Raman spectra of the pure material, per record (README-checked)
EXTRA_FILES = {
    "21321257": ["extracted/Figure 3 data*.txt"],
    "3597385": ["*.txt"],
    "20081556": ["*_raw.txt"],
    "21785768": ["Fig_10_*.txt"],
    "14844501": ["VZ2_017_021_VSCHT_D_0039_v1.csv"],   # 'Raman spectrum for WSe2' (Mn-doped one excluded)
    "17085707": ["VZ2_027_021_VSCHT_D_0071_v1.csv"],   # 'Raman spectrum for WSe2' (MXene composite excluded)
    "5866629": ["*Raman*.txt"],
    "7799200": ["extracted/data/figure_2/c/*.txt"],
}
HBN_MAP = "extracted/data/figure_2/c/Scan Piezo--084--Spec.Data 1 (CRR).mat"


def _hbn_map(path: Path, max_spectra: int = 300, seed: int = 0):
    """WITec map exported to .mat (19,200 spectra). Keep on-flake pixels with a clear
    E2g peak (1355-1380 cm^-1) and subsample them."""
    from scipy.io import loadmat
    s = loadmat(path)
    s = s[[k for k in s if not k.startswith("__")][0]][0, 0]
    data = np.asarray(s["data"], float)
    axis = np.ravel(s["axisscale"][1, 0]).astype(float)
    win = (axis > 1355) & (axis < 1380)
    sig = data[:, win].max(1) - np.median(data, 1)
    noise = np.std(np.diff(data[:, ~win], axis=1), axis=1) + 1e-9
    keep = np.flatnonzero(sig / noise > 10)
    rng = np.random.default_rng(seed)
    keep = rng.choice(keep, size=min(max_spectra, keep.size), replace=False)
    return [(f"map_px{k}", axis, data[k]) for k in sorted(keep)]


def load_zenodo_extra(raw: Path = RAW) -> list[Spectrum]:
    """Measured spectra from extra Zenodo records (CC BY 4.0).

    group_id = the record: all spectra of one publication stay in the same
    partition (same lab, instrument and sample batch -> conservative split).
    """
    out = []
    for rec, (mat, desc, laser, subst) in EXTRA.items():
        d = raw / f"zenodo_{rec}"
        if not d.exists():
            continue
        items = []
        if rec == "22819683":
            for f in sorted(d.glob("Raw_data_Figure[123].xlsx")):  # Figure4 holds model curves
                for sheet, col, x, y in _xlsx_pairs(f):
                    items.append((f"{f.stem}_{sheet}_{col}", x, y))
        else:
            for pat in EXTRA_FILES[rec]:
                for f in sorted(d.glob(pat)):
                    x, y = _read_xy_text(f)
                    items.append((f.stem, x, y))
            if rec == "7799200" and (d / HBN_MAP).exists():
                items += _hbn_map(d / HBN_MAP)
        for name, x, y in items:
            if len(x) < 50:
                continue
            out.append(Spectrum(x=x, y=y, material=mat, stream="experimental", source=f"zenodo_{rec}",
                                group_id=f"zen_{rec}", sample_id=f"zen_{rec}_{re.sub(r'[^A-Za-z0-9]+', '_', name)[:60]}",
                                meta={"laser_nm": laser, "substrate": subst, "note": desc, "file": name}))
    return out
