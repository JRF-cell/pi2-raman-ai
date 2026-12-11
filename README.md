# PI² Project 156 - AI-Assisted Raman Analysis

ESILV A4 PI² Project 156, team P156_T4.
**AI-Assisted Raman Analysis for 2D Electronic Device Quality Control**

The tool takes a Raman spectrum (two-column CSV: Raman shift in cm⁻¹, intensity), processes it, extracts peaks,
predicts the material and its family, for graphene/graphite reports D/G and 2D/G disorder indicators, and for
MoS₂ gives a layer-number hint from the A1g − E2g spacing.

Status: **v0 pipeline (December 2026)**. It runs end to end on public data. The first results are in
[`docs/results_v0.md`](docs/results_v0.md).

## Quick start

```bash
pip install -r requirements.txt
bash scripts/download_data.sh                   # ~25 MB of public CC BY 4.0 data into data/raw/
PYTHONPATH=src python scripts/run_baselines.py  # about 40 s: tables in results/, figures in results/figures/
python scripts/download_zenodo_extra.py         # more measured spectra (graphene, h-BN, MoS₂, WS₂, WSe₂)
PYTHONPATH=src python scripts/run_experiments.py  # ~3 min: results/v1/ (add --cnn for the 1D CNN, slow on CPU)
PYTHONPATH=src python scripts/run_focus.py        # ~2 min: per-spectrum, TMD-only, per-class precision/recall
bash scripts/make_demo_set.sh                   # copies 7 real spectra to data/demo/ for a live demo
streamlit run app/streamlit_app.py              # web demonstrator (upload a CSV or pick an example)
python -m pytest -q tests
```

On Windows (PowerShell), set `PYTHONPATH` once per terminal instead of before each command, and run the
`.sh` script from Git Bash:

```powershell
$env:PYTHONPATH = "src"
python scripts/run_baselines.py
streamlit run app/streamlit_app.py
```

## Data

| Stream | Source | Content | Licence |
|---|---|---|---|
| theoretical | Materials Cloud, Li et al. 2024, doi:10.24435/materialscloud:bq-vp | 3,501 computed Raman stick spectra of 2D materials (FHI-aims, all-electron; geometry PBE + TS-vdW; polarizability by DFPT-LDA; harmonic, non-resonant; paper: Li et al., Sci. Data 2025, doi:10.1038/s41597-025-04593-w) | CC BY 4.0 |
| experimental | Zenodo 17311728, Kurtash et al. | Raman maps of CVD MoS₂ on SiO₂/Si, 532 nm, LabSpec6 `.l6m` files (553 on-flake spectra kept) | CC BY 4.0 |
| experimental | Zenodo 21321257, 3597385, 20081556 | graphene (sensor, LIFT-printed, laser-grown on Ni-Au) | see each record |
| experimental | Zenodo 7799200 | h-BN: WITec map (`.mat`, on-flake pixels with an E2g peak) and one spectrum | see record |
| experimental | Zenodo 5866629 | MoS₂ monolayer flake and pyramid | see record |
| experimental | Zenodo 21785768 | WS₂ (catalyst paper, Raman figure data) | see record |
| experimental | Zenodo 22819683, 14844501, 17085707 | WSe₂ (strained flakes, powder, nanoflowers) | see record |

Each measured record is one group: evaluation on measured spectra is leave-one-source-out.
Not used yet: RRUFF (needs a manual download), C2DB (available on request, CC BY-NC).

`data/inventory.csv` has one row per spectrum: stream, source, licence, material, label, family, group_id,
shift range, laser and substrate. Raw files are not versioned. `scripts/download_data.sh` fetches them.

The `.l6m` format is proprietary. `raman.io.read_l6m` is a reverse-engineered reader, checked against the
expected MoS₂ modes (E2g ≈ 384 cm⁻¹, A1g ≈ 405 cm⁻¹).

## Code (`src/raman/`)

| Module | Role |
|---|---|
| `preprocessing.py` | Validation (NaN, order, duplicates), ALS baseline, Savitzky-Golay smoothing, resampling to a common axis (100-3200 cm⁻¹, 2 cm⁻¹ step), normalisation, Lorentzian broadening of computed sticks |
| `peaks.py` | Peak detection, Lorentzian fit (centre, FWHM, height, area), carbon D/G and 2D/G indicators, MoS₂ A1g − E2g layer hint, peak features |
| `io.py` | Loaders: user CSV, Materials Cloud, Zenodo LabSpec6 |
| `augment.py` | Turns computed spectra into measurement-like ones (width, frequency scale, shift, noise, background, Si peak at 520 cm⁻¹, cropping). Also robustness perturbations |
| `dataset.py` | Labels (graphene, h-BN, MoS₂, WS₂, MoSe₂, WSe₂, other), families, inventory, model-ready matrices |
| `split.py` | **Group** split (sample/source entry, never spectrum by spectrum), 70/15/15 split and leakage check |
| `models.py` | Majority baseline, KNN, SVM, Random Forest, grouped cross-validation, metrics |
| `library.py` | Cosine matching against all 3,501 computed spectra |
| `features.py` | Peak features (binned peak heights + 3 strongest peaks), scikit-learn transformer |
| `cnn.py` | Small 1D CNN with a scikit-learn interface (PyTorch, optional) |

## Repository layout

```text
app/            Streamlit demonstrator
data/           inventory.csv (raw/ and processed/ are not versioned)
docs/           results notes
examples/       example spectra for the app
results/        tables and figures (v0: run_baselines.py, v1/: run_experiments.py)
scripts/        downloads, run_baselines.py, run_experiments.py, plot_frequency_offsets.py
src/raman/      Python package
tests/          pytest unit tests
```

## Team

AISSA Nesrine (coordination), BLANCHET Baptiste (web app), FERHAT Jawed (AI models and evaluation),
HUSSAIN SHAH Fakhar (signal processing), LACAZE Arman (scientific validation), QUENTREC Alice (data).
Project partner: Dr Sabrine Ayari. Academic tutor: Mehdi Arfaoui.

Licence: MIT (code). The datasets keep their own licences (CC BY 4.0, cite the sources).
