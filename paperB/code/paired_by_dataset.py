"""Paired allocation comparisons (B-A, C-A) per dataset: AUROC (primary) and Brier.
Per data seed, average over noise draws; bootstrap over seeds (10,000, seed 2026). Pointwise, unadjusted."""
import collections
import csv
from pathlib import Path

import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
RES = PAPERB / "results"
with (RES / "run_level.csv").open(encoding="utf-8", newline="") as fh:
    run = list(csv.DictReader(fh))

vals = collections.defaultdict(lambda: collections.defaultdict(list))
for r in run:
    if r["arm"] in ("tstr", "augmentation") and r["epsilon"] in ("1.0", "4.0"):
        k = (r["dataset"], r["fraction"], r["epsilon"], r["classifier"], r["arm"])
        vals[k][r["variant"], r["seed"]].append((float(r["auroc"]), float(r["brier"])))

rng = np.random.default_rng(2026)
out = []
for k, d in sorted(vals.items()):
    seeds = sorted({s for _, s in d})
    for comp in ("B", "C"):
        for mi, metric in enumerate(("auroc", "brier")):
            diffs = np.array([np.mean([v[mi] for v in d[comp, s]]) - np.mean([v[mi] for v in d["A", s]]) for s in seeds])
            boots = diffs[rng.integers(0, len(diffs), (10000, len(diffs)))].mean(axis=1)
            lo, hi = np.quantile(boots, [0.025, 0.975])
            good, bad = (lo > 0, hi < 0) if metric == "auroc" else (hi < 0, lo > 0)
            out.append(dict(dataset=k[0], fraction=k[1], epsilon=k[2], classifier=k[3], arm=k[4],
                            comparison=f"{comp}-A", metric=metric, n_seeds=len(seeds),
                            mean_diff=round(float(diffs.mean()), 4), lo=round(float(lo), 4), hi=round(float(hi), 4),
                            direction="better" if good else "worse" if bad else "inconclusive"))

path = RES / "paired_allocation_by_dataset.csv"
with path.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)

tally = collections.defaultdict(collections.Counter)
for r in out:
    if r["classifier"] == "LR":
        tally[r["dataset"], r["arm"], r["comparison"], r["metric"]][r["direction"]] += 1
print("LR, eps 1 and 4, all eligible fractions: counts of better / worse / inconclusive vs A\n")
print(f'{"dataset":<16}{"arm":<14}{"comp":<6}{"metric":<7}{"better":>7}{"worse":>7}{"incon.":>8}')
for (d, a, c, m), t in sorted(tally.items()):
    print(f'{d:<16}{a:<14}{c:<6}{m:<7}{t["better"]:>7}{t["worse"]:>7}{t["inconclusive"]:>8}')
print("\nWrote", path)
