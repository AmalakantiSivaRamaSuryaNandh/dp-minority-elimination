"""Text version of figures/collapse_vs_count_to_noise.png: observed collapse rate (variant A) binned by
x = m * eps / (2 (F + 1)), per dataset, with the elimination probability 0.5 * exp(-x) for reference."""
import csv
from pathlib import Path

import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
rows = []
with (PAPERB / "results" / "collapse_theory_vs_observed.csv").open(encoding="utf-8", newline="") as fh:
    for r in csv.DictReader(fh):
        if r["variant"] == "A" and r["observed_rate"] != "":
            x = float(r["m_minority"]) * float(r["epsilon"]) / (2 * (int(r["F"]) + 1))
            rows.append((r["dataset"], x, float(r["observed_rate"]), float(r["predicted_single_class"])))

edges = [0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, np.inf]
datasets = sorted({d for d, *_ in rows})
print("Observed single-class rate under A, binned by x = m*eps/(2(F+1))   [n conditions in brackets]\n")
head = f'{"x bin":<12}' + "".join(f"{d[:12]:>14}" for d in datasets) + f'{"all":>10}{"0.5exp(-x)":>12}'
print(head)
for lo, hi in zip(edges[:-1], edges[1:]):
    line = f"{lo:g}-{hi:g}".ljust(12)
    allv = []
    for d in datasets:
        v = [o for dd, x, o, p in rows if dd == d and lo <= x < hi]
        allv += v
        line += f"{np.mean(v):>9.3f} [{len(v):>2}]" if v else f'{"-":>14}'
    mid = np.sqrt(lo * hi) if lo > 0 and np.isfinite(hi) else (hi / 2 if lo == 0 else lo * 2)
    line += f"{np.mean(allv):>10.3f}" if allv else f'{"-":>10}'
    line += f"{0.5 * np.exp(-mid):>12.3f}"
    print(line)

print("\nPer dataset: Spearman correlation between x and observed rate (expect strongly negative)")
for d in datasets:
    xs = np.array([x for dd, x, o, p in rows if dd == d])
    os_ = np.array([o for dd, x, o, p in rows if dd == d])
    rx, ro = np.argsort(np.argsort(xs)), np.argsort(np.argsort(os_))
    print(f"  {d:<16} n={len(xs):>3}  rho={np.corrcoef(rx, ro)[0, 1]:+.3f}")
