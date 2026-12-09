# PI² Project 156 - AI-Assisted Raman Analysis

ESILV A4 PI² Project 156, team P156_T4.
**AI-Assisted Raman Analysis for 2D Electronic Device Quality Control**

The tool takes a Raman spectrum (two-column CSV: Raman shift in cm⁻¹, intensity), processes it, extracts peaks,
predicts the material and its family, and for graphene/graphite reports D/G and 2D/G disorder indicators.

Status: **v0 pipeline (December 2026)**. It runs end to end on public data. The first results are in
[`docs/results_v0.md`](docs/results_v0.md).

## Quick start

```bash
pip install -r requirements.txt
bash scripts/download_data.sh                   # ~25 MB of public CC BY 4.0 data into data/raw/
PYTHONPATH=src python scripts/run_baselines.py  # about 40 s: tables in results/, figures in results/figures/
streamlit run app/streamlit_app.py              # web demonstrator (upload a CSV or pick an example)
python -m pytest -q tests
```

## Data

| Stream | Source | Content | Licence |
|---|---|---|---|
| theoretical | Materials Cloud, Li et al. 2024, doi:10.24435/materialscloud:bq-vp | 3,501 computed (DFPT) Raman stick spectra of 2D materials | CC BY 4.0 |
| experimental | Zenodo 17311728, Kurtash et al. | Raman maps of CVD MoS₂ on SiO₂/Si, 532 nm, LabSpec6 `.l6m` files (553 on-flake spectra kept) | CC BY 4.0 |

`data/inventory.csv` has one row per spectrum: stream, source, licence, material, label, family, group_id,
shift range, laser and substrate. Raw files are not versioned. `scripts/download_data.sh` fetches them.

The `.l6m` format is proprietary. `raman.io.read_l6m` is a reverse-engineered reader, checked against the
expected MoS₂ modes (E2g ≈ 384 cm⁻¹, A1g ≈ 405 cm⁻¹).

## Code (`src/raman/`)

| Module | Role |
|---|---|
| `preprocessing.py` | Validation (NaN, order, duplicates), ALS baseline, Savitzky-Golay smoothing, resampling to a common axis (100-3200 cm⁻¹, 2 cm⁻¹ step), normalisation, Lorentzian broadening of computed sticks |
| `peaks.py` | Peak detection, Lorentzian fit (centre, FWHM, height, area), carbon D/G and 2D/G indicators, peak features |
| `io.py` | Loaders: user CSV, Materials Cloud, Zenodo LabSpec6 |
| `augment.py` | Turns computed spectra into measurement-like ones (width, frequency scale, shift, noise, background, Si peak at 520 cm⁻¹, cropping). Also robustness perturbations |
| `dataset.py` | Labels (graphene, h-BN, MoS₂, WS₂, MoSe₂, WSe₂, other), families, inventory, model-ready matrices |
| `split.py` | **Group** split (sample/source entry, never spectrum by spectrum), 70/15/15 split and leakage check |
| `models.py` | Majority baseline, KNN, SVM, Random Forest, grouped cross-validation, metrics |
| `library.py` | Cosine matching against all 3,501 computed spectra |

## Repository layout

```text
app/            Streamlit demonstrator
data/           inventory.csv (raw/ and processed/ are not versioned)
docs/           results notes
examples/       example spectra for the app
results/        tables and figures produced by scripts/run_baselines.py
scripts/        download_data.sh, run_baselines.py
src/raman/      Python package
tests/          pytest unit tests
```

## Team

AISSA Nesrine (coordination), BLANCHET Baptiste (web app), FERHAT Jawed (AI models and evaluation),
HUSSAIN SHAH Fakhar (signal processing), LACAZE Arman (scientific validation), QUENTREC Alice (data).
Project partner: Dr Sabrine Ayari. Academic tutor: Mehdi Arfaoui.

Licence: MIT (code). The datasets keep their own licences (CC BY 4.0, cite the sources).
