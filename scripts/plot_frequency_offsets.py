"""Figure: strongest computed modes (Materials Cloud) vs typical measured peaks."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import raman  # noqa: E402,F401
from raman import io  # noqa: E402

# (label, formula, atoms per cell, [(mode, measured cm-1, window where the computed mode is searched)])
# Windows follow the mode assignment (E' below A1' in MoS2/WS2), not the nearest value.
REF = [("graphene", "C", 2, [("G", 1582, (1300, 1700))]),
       ("h-BN", "BN", 2, [("E2g", 1366, (1300, 1450))]),
       ("MoS$_2$", "MoS2", 3, [("E'", 385, (330, 375)), ("A1'", 405, (380, 420))]),
       ("WS$_2$", "WS2", 3, [("E'", 356, (320, 370)), ("A1'", 418, (390, 430))]),
       ("MoSe$_2$", "MoSe2", 3, [("A1'", 242, (220, 250)), ("E'", 287, (260, 300))]),
       ("WSe$_2$", "WSe2", 3, [("E'/A1'", 250, (225, 260))])]
theo = {(t.material, t.meta.get("natoms")): t for t in io.load_materialscloud()}
fig, ax = plt.subplots(figsize=(7.5, 3.4))
rows = []
for k, (lab, f, nat, modes) in enumerate(REF):
    t = theo[(f, nat)]
    act = t.y / t.y.max()
    for name, meas, (lo, hi) in modes:
        cand = [(a, x) for x, a in zip(t.x, act) if lo <= x <= hi]
        comp = max(cand)[1]  # strongest computed mode in the assignment window
        err = 100 * (comp - meas) / meas
        rows.append((lab, name, comp, meas, err))
labels = [f"{r[0]} {r[1]}" for r in rows]
errs = [r[4] for r in rows]
ax.barh(range(len(rows)), errs, color=["#A75E08" if abs(e) > 3 else "#007F86" for e in errs])
ax.set_yticks(range(len(rows)), labels)
ax.axvline(0, color="k", lw=0.8)
for i, r in enumerate(rows):
    ax.text(min(errs[i], 0) - 0.3, i, f"{r[2]:.0f} vs {r[3]}", va="center", ha="right", fontsize=8)
ax.set(xlabel="computed - measured (% of measured position)", xlim=(-13, 2),
       title="Materials Cloud (DFPT) frequencies vs typical measured peaks")
ax.invert_yaxis()
fig.tight_layout()
out = ROOT / "results" / "v1" / "figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "frequency_offsets.png", dpi=160)
for r in rows:
    print(r)
