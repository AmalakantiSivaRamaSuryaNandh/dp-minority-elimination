"""Publication figures for Paper B (PNG + vector PDF)."""
import collections, csv, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPERB = Path(__file__).resolve().parents[1]
RES, FIG = PAPERB / "results", PAPERB / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
ORDER = ["ckd", "heart_disease", "heart_failure", "ilpd", "hepatitis", "cervical_cancer"]
SHORT = dict(ckd="Kidney", heart_disease="Heart dis.", heart_failure="Heart fail.", ilpd="Liver",
             hepatitis="Hepatitis", cervical_cancer="Cervical")
MARK = dict(zip(ORDER, "osD^vP"))


def read(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


th = read(RES / "collapse_theory_vs_observed.csv")
cond = collections.defaultdict(lambda: [0, 0, 0.0])
for r in read(RES / "collapse_independent_draws.csv"):
    c = cond[r["dataset"], r["variant"], r["fraction"], r["epsilon"]]
    c[0] += int(r["collapsed"]); c[1] += int(r["draws"]); c[2] = float(r["predicted"])

# Figure 1: theory vs observation, two panels
main = [(r["variant"], float(r["predicted_single_class"]), float(r["observed_rate"])) for r in th]
indep = [(v, p, k / n) for (d, v, f, e), (k, n, p) in cond.items()]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.3), sharex=True, sharey=True, layout="constrained")
for ax, title, pts in zip(axes, ("Main experiment (shared sampling seed)", "Independent sampling seeds"), (main, indep)):
    for v in "ABC":
        q = [(p, o) for vv, p, o in pts if vv == v]
        ax.scatter(*zip(*q), s=12, alpha=.65, color=COL[v], label=v, linewidths=0)
    pr = np.array([p for _, p, _ in pts]); ob = np.array([o for _, _, o in pts])
    ax.plot([0, .55], [0, .55], "k--", lw=.8)
    ax.set_xlim(-.01, .55); ax.set_ylim(-.01, .55); ax.set_title(title, fontsize=9)
    ax.text(.02, .5, f"r = {np.corrcoef(pr, ob)[0, 1]:.3f}  (n = {len(pts)})")
axes[0].set_ylabel("Observed single-class rate"); fig.supxlabel("Predicted single-class rate")
axes[1].legend(title="Allocation", loc="lower right", frameon=False)
save(fig, "collapse_theory_vs_observed")

# Figure 2: collapse vs x = m*eps/(2(F+1)), allocation A, independent draws
mf = {(r["dataset"], r["fraction"], r["epsilon"]): (int(r["m_minority"]), int(r["F"])) for r in th if r["variant"] == "A"}
pts = []
for (d, v, f, e), (k, n, p) in cond.items():
    if v == "A":
        m, F = mf[d, f, e]
        pts.append((d, m * float(e) / (2 * (F + 1)), k, n, p))
fig, ax = plt.subplots(figsize=(5.4, 3.6), layout="constrained")
for d in ORDER:
    q = [(x, k / n) for dd, x, k, n, p in pts if dd == d]
    ax.scatter(*zip(*q), s=16, marker=MARK[d], alpha=.45, label=SHORT[d], color="0.45", linewidths=0)
edges = [0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 60]
bx, by, lo, hi, bp = [], [], [], [], []
for a, b in zip(edges[:-1], edges[1:]):
    sel = [(x, k, n, p) for _, x, k, n, p in pts if a <= x < b]
    if not sel:
        continue
    K, N = sum(s[1] for s in sel), sum(s[2] for s in sel)
    bx.append(math.sqrt(a * b)); by.append(K / N); l, h = wilson(K, N); lo.append(K / N - l); hi.append(h - K / N)
    bp.append(np.mean([s[3] for s in sel]))
ax.errorbar(bx, by, yerr=[lo, hi], color="#0072B2", marker="o", lw=1.4, capsize=2, label="Observed (binned, 95% CI)")
ax.plot(bx, bp, color="#D55E00", lw=1.2, ls="-.", label="Predicted (binned)")
xs = np.logspace(-2, 1.8, 200)
ax.plot(xs, .5 * np.exp(-xs), "k--", lw=.9, label=r"Elimination prob. $\frac{1}{2}e^{-x}$")
ax.set_xscale("log"); ax.set_ylim(-.01, .52)
ax.set_xlabel(r"$x = m\,\varepsilon\,/\,(2(F+1))$  (minority count / noise scale)")
ax.set_ylabel("Single-class rate (allocation A)")
ax.legend(fontsize=7, ncols=2, frameon=False)
save(fig, "collapse_vs_count_to_noise")

# Figure 3 (optional): fidelity trade-off
agg = collections.defaultdict(lambda: [[], []])
for r in read(RES / "fidelity.csv"):
    if r["fraction"] in ("0.1", "0.25") and r["epsilon"] in ("1.0", "4.0"):
        agg[r["dataset"], r["variant"]][0].append(float(r["class_prop_error"]))
        agg[r["dataset"], r["variant"]][1].append(float(r["feature_tv"]))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
x = np.arange(len(ORDER)); w = .26
for i, (ax, title) in enumerate(zip(axes, ("Class-proportion error", "Feature-marginal TV distance"))):
    for j, v in enumerate("ABC"):
        ax.bar(x + (j - 1) * w, [np.mean(agg[d, v][i]) for d in ORDER], w, color=COL[v], label=v)
    ax.set_xticks(x, [SHORT[d] for d in ORDER], rotation=30, ha="right"); ax.set_title(title, fontsize=9)
axes[0].legend(title="Allocation", frameon=False)
save(fig, "fidelity_tradeoff")
print("Wrote figures: collapse_theory_vs_observed, collapse_vs_count_to_noise, fidelity_tradeoff (.png + .pdf)")
