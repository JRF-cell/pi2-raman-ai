"""Minimal web demonstrator (v0) - upload a Raman spectrum, see processing, peaks and predictions.

Run from the repository root:
    streamlit run app/streamlit_app.py
Needs data/raw (bash scripts/download_data.sh) and models/app_model.joblib
(created by scripts/run_baselines.py).
"""
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raman import io, peaks  # noqa: E402
from raman.dataset import FAMILY  # noqa: E402
from raman.library import Library  # noqa: E402
from raman.preprocessing import SpectrumError, preprocess  # noqa: E402

st.set_page_config(page_title="P156 Raman AI", layout="wide")
st.title("AI-assisted Raman analysis of 2D materials (P156, v0)")
st.caption("Prototype. Predictions come from models trained on computed spectra; "
           "they are not a certification of material or device quality.")


@st.cache_resource
def load_library():
    """None when the Materials Cloud data is not downloaded (data/raw is not versioned)."""
    return Library(io.load_materialscloud()) if io.MC_DIR.is_dir() else None


@st.cache_resource
def load_model():
    f = ROOT / "models" / "app_model.joblib"
    return joblib.load(f) if f.exists() else None


examples = sorted((ROOT / "examples").glob("*.csv"))
col_u, col_e = st.columns([2, 1])
up = col_u.file_uploader("Two-column CSV: Raman shift (cm-1), intensity", type=["csv", "txt", "dat"])
ex = col_e.selectbox("...or an example", ["-"] + [e.name for e in examples])
src = up if up is not None else (ROOT / "examples" / ex if ex != "-" else None)
laser = st.sidebar.number_input("Laser wavelength (nm, optional)", value=532.0)
if src is None:
    st.info("Upload a spectrum or pick an example.")
    st.stop()

try:
    x, y = io.read_two_column(src)
    p = preprocess(x, y)
except (ValueError, SpectrumError) as e:
    st.error(f"Invalid spectrum: {e}")
    st.stop()

cov = p.covered
pk = peaks.extract_peaks(p.axis[cov], p.intensity[cov])
c1, c2 = st.columns(2)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(p.raw_x, p.raw_y, lw=0.8, label="raw")
ax.plot(p.raw_x, p.baseline, lw=1, label="baseline")
ax.set(xlabel="Raman shift (cm$^{-1}$)", ylabel="intensity", title="Raw signal")
ax.legend()
c1.pyplot(fig)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(p.axis[cov], p.intensity[cov], color="k", lw=1)
for q in pk:
    if q.height > 0.05:
        ax.axvline(q.center, color="r", ls=":", lw=0.7)
ax.set(xlabel="Raman shift (cm$^{-1}$)", ylabel="normalised", title="Processed + detected peaks")
c2.pyplot(fig)

st.subheader("Peaks")
st.dataframe(pd.DataFrame([q.as_dict() for q in pk if q.height > 0.05]).round(2), hide_index=True)

st.subheader("Prediction")
model = load_model()
if model is None:
    st.warning("No trained model found: run scripts/run_baselines.py first.")
else:
    proba = model.predict_proba(p.intensity[None, :])[0]
    order = np.argsort(proba)[::-1]
    top = model.classes_[order[0]]
    conf = proba[order[0]]
    msg = f"**{top}** (family: {FAMILY[top]}), score {conf:.2f}"
    (st.success if conf >= 0.6 else st.warning)(msg + ("" if conf >= 0.6 else " - low confidence"))
    st.bar_chart(pd.Series(proba[order], index=model.classes_[order]))

st.subheader("Closest computed spectra (Materials Cloud library, 3,501 materials)")
library = load_library()
if library is None:
    st.warning("Materials Cloud data not found: run `bash scripts/download_data.sh` first.")
else:
    st.dataframe(library.match(p.intensity, cov, top=5).round(3), hide_index=True)

mos2 = peaks.mos2_indicators(pk)
if mos2["has_E2g"] and mos2["has_A1g"]:
    st.subheader("MoS2 layer indicator")
    st.write(mos2["comment"])
    st.json({k: (round(v, 2) if isinstance(v, float) else v) for k, v in mos2.items() if k != "comment"})

ind = peaks.carbon_indicators(pk, laser)
if ind["has_G"]:
    st.subheader("Carbon disorder indicators")
    st.write(ind["comment"])
    st.json({k: (round(v, 3) if isinstance(v, float) else v) for k, v in ind.items() if k != "comment"})
