"""End-to-end run: inventory -> preprocessing -> baselines -> transfer -> robustness.

Usage (from the repository root, after `bash scripts/download_data.sh`):
    PYTHONPATH=src python scripts/run_baselines.py
Outputs go to results/ (tables) and results/figures/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from raman import augment, io, peaks  # noqa: E402
from raman.augment import AugmentConfig, synth_from_sticks  # noqa: E402
from raman.dataset import FAMILY, build_experimental, build_theoretical, inventory, label_of  # noqa: E402
from raman.library import Library  # noqa: E402
from raman.models import baseline_models, confusion, cross_validate, per_class  # noqa: E402
from raman.preprocessing import DEFAULT_AXIS, preprocess  # noqa: E402
from raman.split import group_counts  # noqa: E402

RES = ROOT / "results"
FIG = RES / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SEED = 0
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


# ------------------------------------------------------------------ 1. data
theo = io.load_materialscloud()
exp = io.load_zenodo_mos2()
log(f"loaded {len(theo)} theoretical, {len(exp)} experimental spectra")
inv = inventory(theo + exp)
(ROOT / "data").mkdir(exist_ok=True)
inv.to_csv(ROOT / "data" / "inventory.csv", index=False)
summary = (inv.groupby(["label", "stream"]).agg(groups=("group_id", "nunique"), spectra=("sample_id", "count"))
           .reset_index())
summary.to_csv(RES / "data_summary.csv", index=False)
log("inventory written\n" + summary.to_string(index=False))

# ---------------------------------------------- 2. preprocessing illustration
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
s = exp[len(exp) // 2]
p = preprocess(s.x, s.y)
axs[0].plot(p.raw_x, p.raw_y, lw=0.8, label="raw (counts)")
axs[0].plot(p.raw_x, p.baseline, lw=1, label="ALS baseline")
ax2 = axs[0].twinx()
ax2.plot(p.axis[p.covered], p.intensity[p.covered], color="k", lw=1, label="processed (norm.)")
found = [pk for pk in peaks.extract_peaks(p.axis[p.covered], p.intensity[p.covered]) if pk.height > 0.1]
for pk in found:
    ax2.axvline(pk.center, color="r", lw=0.6, ls=":")
ax2.text(0.02, 0.6, "fitted peaks (cm$^{-1}$, FWHM):\n" + "\n".join(f"{q.center:.1f}  ({q.fwhm:.1f})" for q in found),
         transform=ax2.transAxes, fontsize=8, color="r", va="top")
axs[0].set(xlabel="Raman shift (cm$^{-1}$)", ylabel="counts", xlim=(100, 480),
           title=f"Experimental MoS$_2$ (Zenodo, 532 nm) - {s.group_id}")
axs[0].legend(loc="upper left", fontsize=8)
ax2.legend(loc="upper right", fontsize=8)
mos2 = next(t for t in theo if t.material == "MoS2" and t.meta.get("natoms") == 3)
rng = np.random.default_rng(1)
for k in range(3):
    xx, yy = synth_from_sticks(mos2.x, mos2.y, rng, AugmentConfig(crop_prob=0))
    pp = preprocess(xx, yy)
    axs[1].plot(pp.axis, pp.intensity + k * 1.1, lw=0.8)
keep = mos2.x > 50
axs[1].vlines(mos2.x[keep], 3.4, 3.4 + mos2.y[keep] / mos2.y.max(), color="k", lw=1.2)
axs[1].set(xlim=(100, 600), xlabel="Raman shift (cm$^{-1}$)", yticks=[],
           title=f"Computed MoS$_2$ ({mos2.sample_id}): sticks (top) -> 3 synthetic spectra")
fig.tight_layout()
fig.savefig(FIG / "preprocessing_examples.png", dpi=150)
plt.close(fig)

# -------------------------------------------- 3. theoretical group-CV baselines
X, meta = build_theoretical(theo, n_target=40, n_other_entries=300, n_per_other=2, seed=SEED)
log(f"theoretical training set: {X.shape}, groups={meta.group_id.nunique()}")
group_counts(meta).to_csv(RES / "theoretical_group_counts.csv")
models = baseline_models(SEED)
scores, oof = cross_validate(X, meta, models, n_splits=3, seed=SEED)
scores.to_csv(RES / "theoretical_groupcv_scores.csv", index=False)
log("group 3-fold CV (theoretical, unseen material entries):\n" + scores.to_string(index=False))
best = scores.iloc[0]["model"]
labels = sorted(meta.label.unique())
per_class(meta.label, oof[best]).to_csv(RES / f"theoretical_per_class_{best}.csv")
cm = confusion(meta.label, oof[best], labels)
cm.to_csv(RES / f"theoretical_confusion_{best}.csv")
fig, ax = plt.subplots(figsize=(6, 5))
ax.imshow(cm.values, cmap="Blues")
ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
ax.set_yticks(range(len(labels)), labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=8)
ax.set(xlabel="predicted", ylabel="true", title=f"{best}: group 3-fold CV (computed spectra)")
fig.tight_layout()
fig.savefig(FIG / "confusion_theoretical.png", dpi=150)
plt.close(fig)

# --------------------------------- 4. transfer: train on theory, test on measured MoS2
Xe, me = build_experimental(exp)
rows = []
for name, m in baseline_models(SEED).items():
    m.fit(X, meta.label)
    pe = m.predict(Xe)
    fam = pd.Series(pe).map(FAMILY)
    rows.append({"model": name, "n_spectra": len(pe), "groups": me.group_id.nunique(),
                 "pred_MoS2": float(np.mean(pe == "MoS2")), "pred_family_TMD": float(np.mean(fam == "TMD")),
                 "most_common_prediction": pd.Series(pe).value_counts().index[0]})
    if name == "knn":  # best transfer to measured spectra in this run -> used by the app
        app_model = m
transfer = pd.DataFrame(rows)
transfer.to_csv(RES / "transfer_theo_to_exp.csv", index=False)
log("transfer theoretical -> experimental MoS2:\n" + transfer.to_string(index=False))

# ------------------------------------------------- 5. library matching (all 3,501)
lib = Library(theo)
lm_rows = []
rng = np.random.default_rng(SEED)
for i in rng.choice(len(exp), size=min(60, len(exp)), replace=False):
    s = exp[i]
    p = preprocess(s.x, s.y)
    top = lib.match(p.intensity, p.covered, top=5)
    rank = next((k + 1 for k, mat in enumerate(top.material) if mat == "MoS2"), None)
    lm_rows.append({"sample_id": s.sample_id, "top1": top.material[0], "top1_sim": top.similarity[0],
                    "top1_scale": top.freq_scale[0], "MoS2_rank_in_top5": rank,
                    "top5": ";".join(top.material)})
lm = pd.DataFrame(lm_rows)
lm.to_csv(RES / "library_matching_exp.csv", index=False)
lib_summary = {"n_queries": len(lm), "top1_MoS2": float((lm.top1 == "MoS2").mean()),
               "top5_MoS2": float(lm.MoS2_rank_in_top5.notna().mean()),
               "library_size": len(lib.meta)}
log(f"library matching on experimental MoS2: {lib_summary}")

# ---------------------------------------------------------- 6. robustness
# Held-out computed entries (fold 0 of the group CV): train on the other groups,
# build *clean* test spectra (fixed width, no noise/background), then degrade
# them with one perturbation at a time and track macro-F1.
from raman.split import group_kfold  # noqa: E402
from raman.models import baseline_models as _bm  # noqa: E402
from sklearn.metrics import f1_score  # noqa: E402

tr, te = next(group_kfold(meta, 3, SEED))
test_groups = set(meta.group_id.iloc[te])
by_group = {t.group_id: t for t in theo}
clean = AugmentConfig(fwhm_range=(8, 8), freq_scale_range=(1, 1), shift_range=(0, 0), noise_range=(0, 0),
                      baseline_range=(0, 0), si_prob=0, crop_prob=0, drop_weak_prob=0)
raw_test, y_test = [], []
for g in sorted(test_groups):
    s = by_group[g]
    xx, yy = synth_from_sticks(s.x, s.y, rng, clean)
    if yy.max() > 0:
        raw_test.append((xx, yy * 1000))
        y_test.append(label_of(s.material))
y_test = np.asarray(y_test)
rob_models = {k: v for k, v in _bm(SEED).items() if k != "majority"}
for m in rob_models.values():
    m.fit(X[tr], meta.label.iloc[tr])
rob = []
for kind, levels in [("noise", [0, 0.02, 0.05, 0.1, 0.2, 0.4]), ("shift", [-20, -10, -5, 0, 5, 10, 20]),
                     ("scale", [0.01, 0.1, 1, 10, 100])]:
    for lv in levels:
        Xp = []
        for x, y in raw_test:
            if kind == "noise":
                y = augment.add_noise(y, lv, rng)
            elif kind == "shift":
                x = augment.shift_axis(x, lv)
            else:
                y = augment.scale_intensity(y, lv)
            Xp.append(preprocess(x, y).intensity)
        Xp = np.asarray(Xp)
        for name, m in rob_models.items():
            rob.append({"perturbation": kind, "level": lv, "model": name,
                        "macro_f1": f1_score(y_test, m.predict(Xp), average="macro")})
rob = pd.DataFrame(rob)
rob.to_csv(RES / "robustness_theoretical_heldout.csv", index=False)
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
for a, (kind, g) in zip(axs, rob.groupby("perturbation", sort=False)):
    for name, gg in g.groupby("model"):
        a.plot(gg.level, gg.macro_f1, "o-", label=name)
    a.set(title=kind, xlabel={"noise": "noise std / max", "shift": "shift (cm$^{-1}$)",
                              "scale": "intensity factor"}[kind])
    if kind == "scale":
        a.set_xscale("log")
axs[0].set_ylabel("macro-F1 (held-out entries)")
axs[0].legend(fontsize=8)
fig.suptitle(f"Robustness on {len(y_test)} held-out computed entries (group fold 0)")
fig.tight_layout()
fig.savefig(FIG / "robustness_theoretical.png", dpi=150)
plt.close(fig)
log("robustness done")

# ---------------------------------------- 7. computed vs measured frequencies
cmp_rows = []
ref = {"graphene": ("C", 2, [1582]), "h-BN": ("BN", 2, [1366]), "MoS2": ("MoS2", 3, [385, 405]),
       "WS2": ("WS2", 3, [356, 418]), "MoSe2": ("MoSe2", 3, [242, 287]), "WSe2": ("WSe2", 3, [250])}
for name, (formula, nat, measured) in ref.items():
    s = next((t for t in theo if t.material == formula and t.meta.get("natoms") == nat), None)
    if s is None:
        continue
    act = s.y / s.y.max()
    strong = sorted(s.x[(act > 0.05) & (s.x > 50)])
    cmp_rows.append({"material": name, "entry": s.sample_id, "computed_strong_modes": [round(v, 1) for v in strong],
                     "typical_measured_modes": measured})
pd.DataFrame(cmp_rows).to_csv(RES / "computed_vs_measured_modes.csv", index=False)

# ------------------------------------------- 8. model + example files for the app
import joblib  # noqa: E402

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump(app_model, ROOT / "models" / "app_model.joblib", compress=3)
exdir = ROOT / "examples"
exdir.mkdir(exist_ok=True)
for s in [exp[0], exp[-1]]:
    pd.DataFrame({"raman_shift_cm-1": s.x, "intensity": s.y}).to_csv(
        exdir / f"measured_MoS2_{s.group_id}_Kurtash2025_CCBY4.csv", index=False)
gx = np.arange(1000, 3000, 1.0)
gen = np.random.default_rng(3)
for name, d_height in [("synthetic_graphene_low_defect", 0.05), ("synthetic_graphene_defective", 0.8)]:
    gy = (d_height * 1e3 * peaks.lorentzian(gx, 1350, 35, 1) + 1e3 * peaks.lorentzian(gx, 1582, 16, 1)
          + 2.2e3 * peaks.lorentzian(gx, 2690, 30, 1) + 200 + 0.05 * gx + gen.normal(0, 25, gx.size))
    pd.DataFrame({"raman_shift_cm-1": gx, "intensity": gy}).to_csv(exdir / f"{name}.csv", index=False)
wse2 = next(t for t in theo if t.material == "WSe2" and t.meta.get("natoms") == 3)
xx, yy = synth_from_sticks(wse2.x, wse2.y, np.random.default_rng(4), AugmentConfig(crop_prob=0, si_prob=1))
pd.DataFrame({"raman_shift_cm-1": xx, "intensity": yy}).to_csv(exdir / "synthetic_WSe2_from_computed_on_Si.csv",
                                                               index=False)

json.dump({"theoretical_cv": scores.to_dict("records"), "transfer": transfer.to_dict("records"),
           "library": lib_summary, "seed": SEED, "runtime_s": round(time.time() - t0, 1)},
          open(RES / "summary.json", "w"), indent=2, default=float)
log("done")
