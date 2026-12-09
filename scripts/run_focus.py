"""Focused analyses asked for at follow-up meeting 2 (report 3).

1. Pipeline steps on one real spectrum (figure).
2. One real spectrum per class -> prediction + confidence of every model (source held out).
3. TMD-only comparison (MoS2, WS2, WSe2 measured; + MoSe2 computed): measured-only vs computed+measured.
4. Per-class precision / recall of the main set-ups.

Usage: PYTHONPATH=src python scripts/run_focus.py   (~2 min; needs the same data as run_experiments.py)
Outputs: results/v1/focus_*.csv, results/v1/figures/pipeline_steps.png, per_spectrum.png
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
import raman  # noqa: E402,F401  (torch before scikit-learn)

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import f1_score, precision_recall_fscore_support  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from raman import io, peaks  # noqa: E402
from raman.dataset import FAMILY, build_theoretical, label_of  # noqa: E402
from raman.features import PeakBinFeatures  # noqa: E402
from raman.preprocessing import DEFAULT_AXIS, SpectrumError, preprocess  # noqa: E402
from raman.split import group_kfold  # noqa: E402

OUT = ROOT / "results" / "v1"
FIG = OUT / "figures"
SEED, CAP = 0, 150
rng = np.random.default_rng(SEED)
NAMES = {"knn": "KNN", "svm": "SVM", "random_forest": "Random Forest", "peaks+rf": "Peak features + RF",
         "mlp": "MLP"}


def models():
    return {
        "knn": make_pipeline(PCA(40, random_state=SEED), KNeighborsClassifier(5, metric="cosine")),
        "svm": make_pipeline(StandardScaler(), PCA(60, random_state=SEED),
                             SVC(C=10, class_weight="balanced", probability=True, random_state=SEED)),
        "random_forest": RandomForestClassifier(400, class_weight="balanced_subsample", n_jobs=-1,
                                                random_state=SEED),
        "peaks+rf": make_pipeline(PeakBinFeatures(), RandomForestClassifier(
            400, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
        "mlp": make_pipeline(StandardScaler(), PCA(0.99, svd_solver="full", random_state=SEED),  # 99% variance
                             MLPClassifier((128, 64), alpha=1e-3, max_iter=400, early_stopping=True,
                                           random_state=SEED)),
    }


# ------------------------------------------------------------------ data (same rules as run_experiments.py)
theo = io.load_materialscloud()
raw = io.load_zenodo_mos2() + io.load_zenodo_extra()
E, meta, keep_raw = [], [], []
for s in raw:
    try:
        p = preprocess(s.x, s.y)
    except SpectrumError:
        continue
    lab = s.material if s.material in FAMILY else label_of(s.material)
    if lab == "graphene" and not peaks.carbon_indicators(
            peaks.extract_peaks(p.axis[p.covered], p.intensity[p.covered]))["has_G"]:
        continue
    E.append(p.intensity)
    meta.append({"sample_id": s.sample_id, "label": lab, "source": s.source})
    keep_raw.append(s)
E, meta = np.asarray(E), pd.DataFrame(meta)
idx = np.sort(np.concatenate([g.index.to_numpy()[rng.permutation(len(g))[:CAP]]
                              for _, g in meta.groupby("source")]))
E, meta = E[idx], meta.iloc[idx].reset_index(drop=True)
raw_by_id = {s.sample_id: s for s in keep_raw}
ye, src = meta.label.to_numpy(), meta.source.to_numpy()
X, tmeta = build_theoretical(theo, n_target=40, n_other_entries=300, n_per_other=2, seed=SEED)
yt = tmeta.label.to_numpy()
logo = GroupKFold(n_splits=meta.source.nunique())
print(f"{len(E)} measured spectra, {len(X)} computed (augmented)")

# ------------------------------------------------------------------ 1. pipeline steps figure
ex = next(s for s in keep_raw if s.source == "zenodo_17311728")
p = preprocess(ex.x, ex.y)
pk = peaks.extract_peaks(p.axis[p.covered], p.intensity[p.covered])
fig, ax = plt.subplots(1, 3, figsize=(11, 3.1))
ax[0].plot(p.raw_x, p.raw_y, lw=0.6, label="measured")
ax[0].plot(p.raw_x, p.baseline, lw=1.4, label="fitted baseline (ALS)")
ax[0].set(title="1. Raw spectrum + baseline", xlabel="Raman shift (cm$^{-1}$)", ylabel="counts")
ax[0].legend(fontsize=7)
ax[1].plot(p.axis[p.covered], p.intensity[p.covered], lw=0.8, color="k")
ax[1].set(title="2. Corrected, smoothed, normalised", xlabel="Raman shift (cm$^{-1}$)", ylabel="normalised")
ax[2].plot(p.axis[p.covered], p.intensity[p.covered], lw=0.8, color="0.6")
for q in sorted(pk, key=lambda q: -q.height)[:3]:
    ax[2].axvline(q.center, color="#A75E08", lw=0.8, ls="--")
    ax[2].text(q.center, q.height + 0.04, f"{q.center:.0f}\nFWHM {q.fwhm:.1f}", ha="center", fontsize=7)
ax[2].set(title="3. Peaks found and fitted", xlabel="Raman shift (cm$^{-1}$)", xlim=(330, 460), ylim=(0, 1.35))
fig.suptitle(f"Measured MoS$_2$ (Zenodo 17311728, 532 nm): {p.n_spikes} cosmic spike(s) removed", fontsize=9)
fig.tight_layout()
fig.savefig(FIG / "pipeline_steps.png", dpi=170)
plt.close(fig)

# ------------------------------------------------------------------ 2. one real spectrum per class, every model
picks = {"MoS2": "zenodo_17311728", "WSe2": "zenodo_14844501", "graphene": "zenodo_21321257",
         "h-BN": "zenodo_7799200", "WS2": "zenodo_21785768"}
rows = []
for lab, source in picks.items():
    i = int(np.flatnonzero((ye == lab) & (src == source))[0])
    tr = src != source  # the spectrum's whole source is held out
    for training in ["measured only", "computed + measured"]:
        Xtr = E[tr] if training == "measured only" else np.vstack([E[tr], X])
        ytr = ye[tr] if training == "measured only" else np.concatenate([ye[tr], yt])
        for name, m in models().items():
            m.fit(Xtr, ytr)
            proba = m.predict_proba(E[i:i + 1])[0]
            k = int(np.argmax(proba))
            rows.append({"true": lab, "source": source, "sample_id": meta.sample_id[i], "training": training,
                         "model": NAMES[name], "predicted": m.classes_[k], "confidence": round(float(proba[k]), 2)})
    print("per-spectrum", lab, "done")
per = pd.DataFrame(rows)
per.to_csv(OUT / "focus_per_spectrum.csv", index=False)
wide = per.assign(cell=lambda d: d.predicted + " (" + d.confidence.map("{:.2f}".format) + ")").pivot_table(
    index=["true", "model"], columns="training", values="cell", aggfunc="first")
print(wide.to_string())

fig, axs = plt.subplots(1, len(picks), figsize=(12, 2.4))
for a, (lab, source) in zip(axs, picks.items()):
    i = int(np.flatnonzero((ye == lab) & (src == source))[0])
    cov = E[i] > 0
    a.plot(DEFAULT_AXIS, E[i], lw=0.8, color="k")
    nz = np.flatnonzero(cov)
    a.set_xlim(DEFAULT_AXIS[nz[0]], DEFAULT_AXIS[nz[-1]])
    a.set(title=f"{lab} ({source.replace('zenodo_', 'Zenodo ')})", yticks=[], xlabel="cm$^{-1}$")
    a.title.set_fontsize(8)
fig.tight_layout()
fig.savefig(FIG / "per_spectrum.png", dpi=170)
plt.close(fig)

# ------------------------------------------------------------------ 3. TMD-only comparison
tmd_e = np.isin(ye, ["MoS2", "WS2", "WSe2"])
tmd_t = np.isin(yt, ["MoS2", "WS2", "WSe2", "MoSe2"])
Et, yet, srct = E[tmd_e], ye[tmd_e], src[tmd_e]
lo = GroupKFold(n_splits=len(set(srct)))
rows, preds = [], {}
for training in ["measured only", "computed only", "computed + measured"]:
    for name in ["knn", "svm", "peaks+rf", "mlp"]:
        pred = np.empty(len(yet), dtype=object)
        fixed = models()[name].fit(X[tmd_t], yt[tmd_t]) if training == "computed only" else None
        for tr, te in lo.split(Et, yet, srct):
            if fixed is not None:
                pred[te] = fixed.predict(Et[te])
                continue
            Xtr = Et[tr] if training == "measured only" else np.vstack([Et[tr], X[tmd_t]])
            ytr = yet[tr] if training == "measured only" else np.concatenate([yet[tr], yt[tmd_t]])
            pred[te] = models()[name].fit(Xtr, ytr).predict(Et[te])
        preds[(training, name)] = pred
        r = {"training": training, "model": NAMES[name],
             "macro_f1_3_classes": f1_score(yet, pred, average="macro", labels=["MoS2", "WS2", "WSe2"],
                                            zero_division=0)}
        for c in ["MoS2", "WS2", "WSe2"]:
            r[f"recall_{c}"] = float(np.mean(pred[yet == c] == c))
        rows.append(r)
        print("TMD", r)
tmd = pd.DataFrame(rows)
tmd.to_csv(OUT / "focus_tmd_only.csv", index=False)

# ------------------------------------------------------------------ 4. per-class precision / recall
def pr_rows(setting, y_true, y_pred, labels):
    p_, r_, f_, n_ = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return [{"setting": setting, "class": c, "precision": p_[k], "recall": r_[k], "f1": f_[k], "n": int(n_[k])}
            for k, c in enumerate(labels)]


rows = []
# computed spectra, SVM, 3-fold group CV
pred = np.empty(len(yt), dtype=object)
for tr, te in group_kfold(tmeta, 3, SEED):
    pred[te] = models()["svm"].fit(X[tr], yt[tr]).predict(X[te])
rows += pr_rows("computed: SVM, group CV", yt, pred, sorted(set(yt)))
# measured, leave-one-source-out
for name, training in [("peaks+rf", "measured only"), ("knn", "computed + measured")]:
    pred = np.empty(len(ye), dtype=object)
    for tr, te in logo.split(E, ye, src):
        Xtr = E[tr] if training == "measured only" else np.vstack([E[tr], X])
        ytr = ye[tr] if training == "measured only" else np.concatenate([ye[tr], yt])
        pred[te] = models()[name].fit(Xtr, ytr).predict(E[te])
    rows += pr_rows(f"measured: {NAMES[name]}, {training}, leave-one-source-out", ye, pred, sorted(set(ye)))
pr = pd.DataFrame(rows)
pr.to_csv(OUT / "focus_per_class_pr.csv", index=False)
print(pr.round(2).to_string(index=False))
print("done")
