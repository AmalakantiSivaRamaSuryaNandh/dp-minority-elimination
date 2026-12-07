"""Macros and a figure for elimination vs collapse (deep checks)."""
import csv, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPERB = Path(__file__).resolve().parents[1]
RES, TAB, FIG = PAPERB / "results", PAPERB / "tables", PAPERB / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
M = {}


def mac(k, v):
    assert k.isalpha(), k
    M[k] = str(v)


def read(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


cf = read(RES / "deep_closed_form.csv")
o = np.array([float(r["observed"]) for r in cf]); p = np.array([float(r["closed_form"]) for r in cf])
keep = (o >= .01) | (p >= .01)
sl, ic = np.polyfit(p[keep], o[keep], 1)
mac("cfR", f"{np.corrcoef(p[keep], o[keep])[0, 1]:.3f}"); mac("cfN", int(keep.sum()))
mac("cfSlope", f"{sl:.2f}"); mac("cfMae", f"{np.mean(np.abs(p[keep] - o[keep])):.3f}")
mac("cfRAll", f"{np.corrcoef(p, o)[0, 1]:.3f}")

th = {(r["dataset"], r["fraction"], r["epsilon"]): (int(r["m_minority"]), int(r["F"]))
      for r in read(RES / "collapse_theory_vs_observed.csv") if r["variant"] == "A"}
ns = read(RES / "deep_synthetic_size.csv")
pts, diffs = [], []
for r in ns:
    m, F = th[r["dataset"], r["fraction"], r["epsilon"]]
    x = m * float(r["epsilon"]) / (2 * (F + 1))
    diffs.append(abs(0.5 * math.exp(-x) - float(r["elimination"])))
    pts.append((x, float(r["elimination"]), float(r["collapse_1x"]), float(r["collapse_5x"]), float(r["collapse_20x"])))
mac("elimMaxDiff", f"{max(diffs):.3f}"); mac("nElimConditions", len(diffs))

ck = {r["epsilon"]: r for r in ns if r["dataset"] == "ckd"}["1.0"]
mac("ckdElimOne", f'{float(ck["elimination"]):.2f}')
for col, tag in (("collapse_1x", "One"), ("collapse_5x", "Five"), ("collapse_20x", "Twenty")):
    mac(f"ckdCollapse{tag}X", f"{float(ck[col]):.2f}")
mac("ckdShareElim", f'{float(ck["minority_share_if_eliminated"]):.2f}'); mac("ckdTrueShare", f'{float(ck["true_minority_share"]):.3f}')
cv = {r["epsilon"]: r for r in ns if r["dataset"] == "cervical_cancer"}["1.0"]
mac("cervShareElim", f'{float(cv["minority_share_if_eliminated"]):.2f}'); mac("cervTrueShare", f'{float(cv["true_minority_share"]):.2f}')
sm = {r["epsilon"]: r for r in read(RES / "deep_smoothing.csv") if r["dataset"] == "ckd"}["1.0"]
mac("ckdSmoothLow", f'{float(sm["collapse_s0.1"]):.2f}'); mac("ckdSmoothMid", f'{float(sm["collapse_s0.5"]):.2f}')
mac("ckdSmoothHigh", f'{float(sm["collapse_s1"]):.2f}')
(TAB / "values_deep.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n", encoding="utf-8")
for k, v in M.items():
    print(f"{k} = {v}")

pts.sort()
xs = np.array([q[0] for q in pts])
fig, ax = plt.subplots(figsize=(5.4, 3.5), layout="constrained")
grid = np.logspace(np.log10(xs.min() * 0.7), np.log10(xs.max() * 1.4), 200)
ax.plot(grid, 0.5 * np.exp(-grid), "k-", lw=1, label=r"Elimination, exact: $\frac{1}{2}e^{-x}$")
ax.scatter(xs, [q[1] for q in pts], s=22, color="k", marker="o", label="Elimination (simulated)", zorder=3)
for i, (lab, col, mk) in enumerate((("Single-class, $n_{syn}=n$", "#0072B2", "^"),
                                    ("Single-class, $n_{syn}=5n$", "#D55E00", "s"),
                                    ("Single-class, $n_{syn}=20n$", "#009E73", "D")), start=2):
    ax.scatter(xs, [q[i] for q in pts], s=16, color=col, marker=mk, alpha=.8, label=lab)
ax.set_xscale("log"); ax.set_ylim(-.01, .52)
ax.set_xlabel(r"$x = m\,\varepsilon\,/\,(2(F+1))$"); ax.set_ylabel("Probability (allocation A)")
ax.legend(fontsize=7, frameon=False)
fig.savefig(FIG / "elimination_vs_synthetic_size.png", dpi=300, bbox_inches="tight")
fig.savefig(FIG / "elimination_vs_synthetic_size.pdf", bbox_inches="tight")
print("Wrote tables/values_deep.tex and figures/elimination_vs_synthetic_size.png/.pdf")
