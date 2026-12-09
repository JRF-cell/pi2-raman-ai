"""Experiments v1 (report 3): more measured data, more models, source-level evaluation.

Usage (repository root, after scripts/download_data.sh and scripts/download_zenodo_extra.py):
    PYTHONPATH=src python scripts/run_experiments.py            # ~3 min, no CNN
    PYTHONPATH=src python scripts/run_experiments.py --cnn      # adds the 1D CNN to sections 1-2 (slow on CPU)
Outputs: results/v1/*.csv, results/v1/figures/*.png
"""
from __future__ import annotations

import json
import sys
import time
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
import raman  # noqa: E402,F401  (loads torch before scikit-learn, see raman/__init__.py)

from sklearn.decomposition import PCA  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import GridSearchCV, GroupKFold  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from raman import augment, io, peaks  # noqa: E402

from raman.cnn import CNN1DClassifier  # noqa: E402
from raman.dataset import FAMILY, build_theoretical, inventory, label_of  # noqa: E402
from raman.features import PeakBinFeatures  # noqa: E402
from raman.preprocessing import DEFAULT_AXIS, SpectrumError, preprocess  # noqa: E402
from raman.split import group_kfold  # noqa: E402

OUT = ROOT / "results" / "v1"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 0
WITH_CNN = "--cnn" in sys.argv
CAP_PER_SOURCE = 150  # keep big maps from dominating
t0 = time.time()
rng = np.random.default_rng(SEED)


def log(m):
    print(f"[{time.time() - t0:6.1f}s] {m}", flush=True)


def models(seed=SEED, with_cnn=None):
    with_cnn = WITH_CNN if with_cnn is None else with_cnn
    svm = make_pipeline(StandardScaler(), PCA(60, random_state=seed),
                        SVC(C=10, gamma="scale", class_weight="balanced", probability=True, random_state=seed))
    m = {
        "majority": DummyClassifier(strategy="most_frequent"),
        "knn": make_pipeline(PCA(40, random_state=seed), KNeighborsClassifier(5, metric="cosine")),
        "svm": svm,
        "random_forest": RandomForestClassifier(400, class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
        "peaks+rf": make_pipeline(PeakBinFeatures(), RandomForestClassifier(400, class_weight="balanced_subsample",
                                                                            n_jobs=-1, random_state=seed)),
        "peaks+svm": make_pipeline(PeakBinFeatures(), StandardScaler(),
                                   SVC(C=10, class_weight="balanced", probability=True, random_state=seed)),
        "mlp": make_pipeline(StandardScaler(), PCA(100, random_state=seed),
                             MLPClassifier((128, 64), alpha=1e-3, max_iter=400, early_stopping=True,
                                           random_state=seed)),
    }
    if with_cnn:
        m["cnn1d"] = CNN1DClassifier(epochs=20, seed=seed)
    return m


def evaluate(y, p, labels=None):
    return {"macro_f1": f1_score(y, p, average="macro", labels=labels, zero_division=0),
            "accuracy": float(np.mean(np.asarray(y) == np.asarray(p)))}


def plot_cm(y, p, labels, title, path):
    cm = confusion_matrix(y, p, labels=labels)
    fig, ax = plt.subplots(figsize=(5.6, 4.8))
    ax.imshow(cm / np.maximum(cm.sum(1, keepdims=True), 1), cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                    color="white" if cm[i, j] > 0.6 * max(cm[i].sum(), 1) else "black")
    ax.set(xlabel="predicted", ylabel="true", title=title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# =========================================================== 0. data
theo = io.load_materialscloud()
exp_raw = io.load_zenodo_mos2() + io.load_zenodo_extra()
log(f"{len(theo)} theoretical, {len(exp_raw)} experimental spectra")

# preprocess experimental spectra + label-evidence filter for carbon (a G band must be present)
E, Emeta, Ecov, carbon_rows = [], [], [], []
for s in exp_raw:
    try:
        p = preprocess(s.x, s.y)
    except SpectrumError:
        continue
    lab = s.material if s.material in FAMILY else label_of(s.material)
    if lab == "graphene":
        c = peaks.carbon_indicators(peaks.extract_peaks(p.axis[p.covered], p.intensity[p.covered]))
        carbon_rows.append({"source": s.source, "sample_id": s.sample_id, **{k: c[k] for k in
                            ("has_D", "has_G", "has_2D", "G_pos", "G_fwhm", "2D_pos", "2D_fwhm", "ID_IG", "I2D_IG")}})
        if not c["has_G"]:
            continue  # off-flake pixel: no evidence for the label
    E.append(p.intensity)
    Ecov.append(p.covered)
    Emeta.append({"sample_id": s.sample_id, "label": lab, "family": FAMILY[lab], "source": s.source,
                  "group_id": s.source, "stream": s.stream})
E, Ecov, Emeta = np.asarray(E), np.asarray(Ecov), pd.DataFrame(Emeta)
# cap spectra per source (maps) so one source does not dominate
keep = np.concatenate([g.index.to_numpy()[rng.permutation(len(g))[:CAP_PER_SOURCE]]
                       for _, g in Emeta.groupby("source")])
keep.sort()
E, Ecov, Emeta = E[keep], Ecov[keep], Emeta.iloc[keep].reset_index(drop=True)
carbon = pd.DataFrame(carbon_rows)
carbon.to_csv(OUT / "carbon_indicators_measured.csv", index=False)

inv = inventory(theo + exp_raw)
inv.to_csv(ROOT / "data" / "inventory.csv", index=False)
tab = (inv.assign(label=inv.material.where(inv.stream == "experimental", inv.label))
       .groupby(["label", "stream"]).agg(sources=("source", "nunique"), groups=("group_id", "nunique"),
                                          spectra=("sample_id", "count")).reset_index())
tab.to_csv(OUT / "data_summary.csv", index=False)
used = Emeta.groupby("label").agg(sources=("source", "nunique"), spectra=("sample_id", "count"))
used.to_csv(OUT / "experimental_used.csv")
log("data summary\n" + tab.to_string(index=False) + "\nexperimental used (after filter/cap)\n" + used.to_string())

# =========================================================== 1. computed spectra, group CV
X, meta = build_theoretical(theo, n_target=40, n_other_entries=300, n_per_other=2, seed=SEED)
y = meta.label.to_numpy()
rows, oof = [], {}
for name, m in models().items():
    pred = np.empty(len(y), dtype=object)
    for tr, te in group_kfold(meta, 3, SEED):
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    oof[name] = pred
    targets = sorted(set(y) - {"other"})
    rows.append({"model": name, **evaluate(y, pred),
                 "macro_f1_targets": f1_score(y, pred, average="macro", labels=targets, zero_division=0)})
    log(f"theoretical CV {name}: {rows[-1]}")
# SVM with grouped inner tuning (C, gamma) -- nested: inner GroupKFold on training groups only
pred = np.empty(len(y), dtype=object)
best_params = []
for tr, te in group_kfold(meta, 3, SEED):
    pipe = make_pipeline(StandardScaler(), PCA(60, random_state=SEED),
                         SVC(class_weight="balanced", random_state=SEED))
    gs = GridSearchCV(pipe, {"svc__C": [1, 10, 100], "svc__gamma": ["scale", 1e-3, 1e-2]},
                      cv=GroupKFold(3), scoring="f1_macro", n_jobs=-1)
    gs.fit(X[tr], y[tr], groups=meta.group_id.iloc[tr])
    best_params.append(gs.best_params_)
    pred[te] = gs.predict(X[te])
oof["svm_tuned"] = pred
rows.append({"model": "svm_tuned", **evaluate(y, pred),
             "macro_f1_targets": f1_score(y, pred, average="macro", labels=sorted(set(y) - {"other"}),
                                          zero_division=0)})
theo_scores = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
theo_scores.to_csv(OUT / "theoretical_groupcv.csv", index=False)
json.dump(best_params, open(OUT / "svm_tuned_params.json", "w"), indent=1, default=str)
best_theo = theo_scores.iloc[0]["model"]
labels_t = sorted(set(y))
plot_cm(y, oof[best_theo], labels_t, f"{best_theo}: computed spectra, unseen entries", FIG / "cm_theoretical.png")
log("theoretical\n" + theo_scores.to_string(index=False))

# =========================================================== 2. measured spectra, leave-one-source-out
ye = Emeta.label.to_numpy()
src = Emeta.source.to_numpy()
classes_e = sorted(set(ye))
multi_source = [c for c in classes_e if Emeta[Emeta.label == c].source.nunique() >= 2]
logo = GroupKFold(n_splits=Emeta.source.nunique())
rows, oof_e = [], {}
for name, m in models().items():
    pred = np.empty(len(ye), dtype=object)
    for tr, te in logo.split(E, ye, src):
        if len(set(ye[tr])) < 2:
            pred[te] = ye[tr][0]
            continue
        m.fit(E[tr], ye[tr])
        pred[te] = m.predict(E[te])
    oof_e[name] = pred
    sel = np.isin(ye, multi_source)
    rows.append({"model": name, **evaluate(ye, pred),
                 "macro_f1_multisource_classes": f1_score(ye[sel], pred[sel], average="macro",
                                                          labels=multi_source, zero_division=0)})
    log(f"measured LOSO {name}: {rows[-1]}")
exp_scores = pd.DataFrame(rows).sort_values("macro_f1_multisource_classes", ascending=False)
exp_scores.to_csv(OUT / "experimental_loso.csv", index=False)
best_exp = exp_scores.iloc[0]["model"]
plot_cm(ye, oof_e[best_exp], classes_e, f"{best_exp}: measured, leave-one-source-out", FIG / "cm_experimental.png")
per_source = (pd.DataFrame({"source": src, "label": ye, "pred": oof_e[best_exp]})
              .assign(correct=lambda d: d.label == d.pred)
              .groupby(["label", "source"]).agg(spectra=("correct", "size"), accuracy=("correct", "mean"),
                                                most_common_pred=("pred", lambda s: s.value_counts().index[0])))
per_source.to_csv(OUT / "experimental_loso_per_source.csv")
log("measured LOSO\n" + exp_scores.to_string(index=False) + "\n" + per_source.to_string())

# shortcut check: can the *spectral range alone* predict the class?
cov_feat = Ecov[:, ::10].astype(float)
pred = np.empty(len(ye), dtype=object)
for tr, te in logo.split(E, ye, src):
    m = RandomForestClassifier(200, random_state=SEED).fit(cov_feat[tr], ye[tr])
    pred[te] = m.predict(cov_feat[te])
shortcut = {"range_only_macro_f1": f1_score(ye, pred, average="macro", zero_division=0),
            "range_only_accuracy": float(np.mean(pred == ye))}
log(f"range-only shortcut: {shortcut}")

# =========================================================== 3. computed + measured training
# For each held-out measured source: train on (all computed augmented) + (other measured sources).
rows = []
for setting in ["measured_only", "computed_only", "computed+measured"]:
    for name in ["knn", "svm", "random_forest", "peaks+rf"]:
        pred = np.empty(len(ye), dtype=object)
        fixed = models()[name].fit(X, y) if setting == "computed_only" else None  # same model for every fold
        for tr, te in logo.split(E, ye, src):
            if fixed is not None:
                pred[te] = fixed.predict(E[te])
                continue
            Xtr = E[tr] if setting == "measured_only" else np.vstack([E[tr], X])
            ytr = ye[tr] if setting == "measured_only" else np.concatenate([ye[tr], y])
            pred[te] = models()[name].fit(Xtr, ytr).predict(E[te])
        sel = np.isin(ye, multi_source)
        rows.append({"training": setting, "model": name, **evaluate(ye, pred),
                     "macro_f1_multisource_classes": f1_score(ye[sel], pred[sel], average="macro",
                                                              labels=multi_source, zero_division=0)})
        log(f"mixed {setting} {name}: {rows[-1]}")
mixed = pd.DataFrame(rows)
mixed.to_csv(OUT / "mixed_training.csv", index=False)

# =========================================================== 4. robustness (measured, LOSO-trained best model)
rows = []
# use the raw measured spectra of the multi-source classes; model trained on all other sources each time
raw_by_id = {s.sample_id: s for s in exp_raw}
grid = [("noise", lv) for lv in [0, 0.02, 0.05, 0.1, 0.2]] + \
       [("shift", lv) for lv in [-15, -8, -4, 0, 4, 8, 15]] + [("scale", lv) for lv in [0.01, 1, 100]]
preds = {g: np.empty(len(ye), dtype=object) for g in grid}
for tr, te in logo.split(E, ye, src):
    m = models()[best_exp].fit(E[tr], ye[tr])  # one model per held-out source, reused for every perturbation
    for kind, lv in grid:
        Xp = []
        for sid in Emeta.sample_id.iloc[te]:
            s = raw_by_id[sid]
            x, yy = s.x, s.y
            if kind == "noise":
                yy = augment.add_noise(yy, lv, rng)
            elif kind == "shift":
                x = augment.shift_axis(x, lv)
            else:
                yy = augment.scale_intensity(yy, lv)
            Xp.append(preprocess(x, yy).intensity)
        preds[(kind, lv)][te] = m.predict(np.asarray(Xp))
sel = np.isin(ye, multi_source)
for (kind, lv), p in preds.items():
    rows.append({"perturbation": kind, "level": lv, "model": best_exp,
                 "macro_f1_multisource": f1_score(ye[sel], p[sel], average="macro",
                                                  labels=multi_source, zero_division=0)})
log("robustness done")
rob = pd.DataFrame(rows)
rob.to_csv(OUT / "robustness_measured.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
for a, (kind, g) in zip(axs, rob.groupby("perturbation", sort=False)):
    a.plot(g.level, g.macro_f1_multisource, "o-")
    a.set(title=kind, xlabel={"noise": "noise std / max", "shift": "shift (cm$^{-1}$)",
                              "scale": "intensity factor"}[kind], ylim=(0, 1.02))
    if kind == "scale":
        a.set_xscale("log")
axs[0].set_ylabel("macro-F1 (held-out sources)")
fig.suptitle(f"Robustness of {best_exp} on measured spectra (leave-one-source-out)")
fig.tight_layout()
fig.savefig(FIG / "robustness_measured.png", dpi=160)
plt.close(fig)

# =========================================================== 5. carbon indicators figure
cg = carbon[carbon.has_G].copy()
names = {"zenodo_21321257": "sensor graphene", "zenodo_3597385": "LIFT-printed graphene",
         "zenodo_20081556": "laser-grown graphene (Ni-Au)"}
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for srcname, g in cg.groupby("source"):
    axs[0].scatter(g.ID_IG, g.I2D_IG.fillna(0), label=names.get(srcname, srcname), s=25)
    axs[1].scatter(g.G_fwhm, g.ID_IG, s=25)
axs[0].set(xlabel="I(D)/I(G)", ylabel="I(2D)/I(G)  (0 = no 2D band)", title="Disorder vs layer indicators")
axs[1].set(xlabel="G FWHM (cm$^{-1}$)", ylabel="I(D)/I(G)", title="G width vs D/G")
axs[0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(FIG / "carbon_indicators.png", dpi=160)
plt.close(fig)
carbon_summary = (carbon.groupby("source").agg(spectra=("has_G", "size"), with_G=("has_G", "sum"),
                                                ID_IG_median=("ID_IG", "median"), I2D_IG_median=("I2D_IG", "median"),
                                                G_fwhm_median=("G_fwhm", "median"), twoD_fwhm_median=("2D_fwhm", "median")))
carbon_summary.to_csv(OUT / "carbon_summary.csv")
log("carbon\n" + carbon_summary.round(2).to_string())

# =========================================================== 6. measured examples figure
fig, ax = plt.subplots(figsize=(10, 4.2))
off = 0
for lab in classes_e:
    i = np.flatnonzero(ye == lab)[0]
    cov = Ecov[i]
    ax.plot(DEFAULT_AXIS[cov], E[i][cov] + off, lw=0.9, label=f"{lab} ({Emeta.source[i].replace('zenodo_', 'Zenodo ')})")
    off += 1.15
ax.set(xlabel="Raman shift (cm$^{-1}$)", ylabel="normalised intensity (offset)", yticks=[],
       title="One processed measured spectrum per class")
ax.legend(fontsize=8, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "measured_examples.png", dpi=160)
plt.close(fig)

# =========================================================== 7. interpretability: peak-feature importances
pf = PeakBinFeatures()
rf = RandomForestClassifier(400, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)
rf.fit(pf.transform(E), ye)
imp = pd.Series(rf.feature_importances_, index=pf.get_feature_names_out()).sort_values(ascending=False)
imp.head(15).to_csv(OUT / "peak_feature_importance_measured.csv")
fig, ax = plt.subplots(figsize=(6, 3.8))
imp.head(12)[::-1].plot.barh(ax=ax)
ax.set(xlabel="importance (mean decrease in impurity)", title="Random Forest on peak features (measured)")
fig.tight_layout()
fig.savefig(FIG / "feature_importance.png", dpi=160)
plt.close(fig)

json.dump({"theoretical": theo_scores.to_dict("records"), "experimental_loso": exp_scores.to_dict("records"),
           "shortcut_range_only": shortcut, "mixed": mixed.to_dict("records"),
           "multi_source_classes": multi_source, "best_theoretical": best_theo, "best_experimental": best_exp,
           "runtime_s": round(time.time() - t0, 1)}, open(OUT / "summary.json", "w"), indent=1, default=float)
log("done")
