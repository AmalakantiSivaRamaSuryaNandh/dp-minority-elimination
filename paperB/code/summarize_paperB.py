"""Paper B summary: no-information references, LR Brier/AUROC table, split-level collapse check, figures."""
import collections
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPERB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPERB / "code"))
import run_paperB as rp

RES, FIG = PAPERB / "results", PAPERB / "figures"
FIG.mkdir(exist_ok=True)


def read(p):
    with p.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(p, rows):
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# 1. No-information Brier references per dataset (constant 0.5; constant = training prevalence)
refs = [dict(dataset="ckd", test_rows=80, test_pos=50, train_prev=150 / 240)]
for name in rp.DATASETS:
    x, y, *_ = rp.load(name)
    tr, va, te = rp.split_indices(y)
    refs.append(dict(dataset=name, test_rows=len(te), test_pos=int(y[te].sum()), train_prev=float(y[tr].mean())))
for r in refs:
    p, q = r["test_pos"] / r["test_rows"], r["train_prev"]
    r["train_prev"] = round(q, 4)
    r["brier_const_half"] = 0.25
    r["brier_train_prevalence"] = round(p * (1 - q) ** 2 + (1 - p) * q ** 2, 4)
write(RES / "no_information_by_dataset.csv", refs)
noinfo = {r["dataset"]: r["brier_train_prevalence"] for r in refs}
print("No-information Brier (predict training prevalence):")
for r in refs:
    print(f'  {r["dataset"]:<16} test {r["test_pos"]}/{r["test_rows"]} positive  ->  {r["brier_train_prevalence"]:.4f}')

# 2. LR table (new datasets): mean Brier and AUROC, fractions 10%/25%, eps 1 and 4
run = read(RES / "run_level.csv")
cell = collections.defaultdict(lambda: [[], []])
for r in run:
    if r["classifier"] != "LR" or r["fraction"] not in ("0.1", "0.25"):
        continue
    if r["arm"] == "real_only":
        key = (r["dataset"], r["fraction"], "real")
    elif r["arm"] == "tstr" and r["epsilon"] in ("1.0", "4.0"):
        key = (r["dataset"], r["fraction"], f'{r["variant"]} eps{float(r["epsilon"]):g}')
    else:
        continue
    cell[key][0].append(float(r["brier"]))
    cell[key][1].append(float(r["auroc"]))
table = []
for (d, f, lab), (b, a) in sorted(cell.items()):
    mb = float(np.mean(b))
    table.append(dict(dataset=d, fraction=f, setting=lab, mean_brier=round(mb, 4), mean_auroc=round(float(np.mean(a)), 4),
                      no_info_brier=noinfo[d], beats_no_info=mb < noinfo[d], n=len(b)))
write(RES / "summary_lr_brier_auroc.csv", table)
print(f'\n{"dataset":<16}{"frac":<6}{"setting":<10}{"Brier":>8}{"AUROC":>8}  beats no-info?')
for t in table:
    print(f'{t["dataset"]:<16}{t["fraction"]:<6}{t["setting"]:<10}{t["mean_brier"]:>8.4f}{t["mean_auroc"]:>8.4f}  {t["beats_no_info"]}')

# 3. Split-level collapse check: are collapses clustered by (seed, fraction)?
blocks = collections.defaultdict(lambda: collections.Counter())
for r in run:
    if r["arm"] == "tstr" and r["classifier"] == "LR" and r["synthetic_single_class"] == "True":
        blocks[r["dataset"], r["variant"]][(r["seed"], r["fraction"])] += 1
print("\nCollapsed fits grouped by (seed, fraction), variants B and C:")
for (d, v), c in sorted(blocks.items()):
    if v in ("B", "C"):
        print(f"  {d:<16} {v}: " + ", ".join(f"seed {s} frac {f}: {k}" for (s, f), k in sorted(c.items())))

# 4. Figures
th = read(RES / "collapse_theory_vs_observed.csv")
colors = {"A": "#0072B2", "B": "#D55E00", "C": "#009E73"}
fig, ax = plt.subplots(figsize=(4.2, 4.0), layout="constrained")
for v in "ABC":
    pts = [(float(r["predicted_single_class"]), float(r["observed_rate"])) for r in th if r["variant"] == v and r["observed_rate"] != ""]
    ax.scatter(*zip(*pts), s=14, alpha=.7, color=colors[v], label=v)
ax.plot([0, 1], [0, 1], "k--", lw=1)
ax.set_xlabel("Predicted single-class rate")
ax.set_ylabel("Observed single-class rate")
ax.set_title("Collapse: theory vs observation (6 datasets)")
ax.legend(title="Allocation")
fig.savefig(FIG / "collapse_theory_vs_observed.png", dpi=220)

fig, ax = plt.subplots(figsize=(5.2, 3.8), layout="constrained")
markers = dict(zip(["ckd", *rp.DATASETS], "osD^vP"))
for d in markers:
    pts = [(float(r["m_minority"]) * float(r["epsilon"]) / (2 * (int(r["F"]) + 1)), float(r["observed_rate"]))
           for r in th if r["dataset"] == d and r["variant"] == "A" and r["observed_rate"] != ""]
    if pts:
        ax.scatter(*zip(*pts), s=22, marker=markers[d], alpha=.8, label=d)
xs = np.logspace(-2, 1.3, 200)
ax.plot(xs, 0.5 * np.exp(-xs), "k--", lw=1, label="P(minority count eliminated)")
ax.set_xscale("log")
ax.set_xlabel(r"Minority count / noise scale,  $m\,\varepsilon / (2(F+1))$")
ax.set_ylabel("Observed single-class rate (A)")
ax.legend(fontsize=7)
fig.savefig(FIG / "collapse_vs_count_to_noise.png", dpi=220)
print("\nWrote results/no_information_by_dataset.csv, results/summary_lr_brier_auroc.csv,")
print("      figures/collapse_theory_vs_observed.png, figures/collapse_vs_count_to_noise.png")
