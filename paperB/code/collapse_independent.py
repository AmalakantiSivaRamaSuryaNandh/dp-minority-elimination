"""Collapse-only replication with independent sampling seeds per draw (no classifiers).
Uses run_paperB.allocate (same mechanism as the main run) and compares with the analytical prediction."""
import csv
import sys
from pathlib import Path

import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPERB / "code"))
sys.path.insert(0, str(PAPERB.parent / "paper4" / "colab"))
import run_paperB as rp
from run_mst_aim_colab import load_study

DRAWS = 50
data = {}
x, y, _, sizes, _, subs = load_study()
data["ckd"] = (x, y, list(sizes), dict(subs))
for name in rp.DATASETS:
    x, y, _, sizes, _ = rp.load(name)
    tr, _, _ = rp.split_indices(y)
    data[name] = (x, y, sizes, {k: v for k, v in rp.subsets(y, tr).items() if v is not None})

theory = {}
with (PAPERB / "results" / "collapse_theory_vs_observed.csv").open(encoding="utf-8", newline="") as fh:
    for r in csv.DictReader(fh):
        theory[r["dataset"], r["variant"], float(r["fraction"]), float(r["epsilon"])] = float(r["predicted_single_class"])

rows = []
for di, (name, (x, y, sizes, subs)) in enumerate(data.items()):
    for (seed, f), ix in sorted(subs.items()):
        tx, ty, n = x[ix], y[ix], len(ix)
        for vi, v in enumerate(rp.VARIANTS):
            for ei, eps in enumerate(rp.EPSILONS):
                k = 0
                for d in range(DRAWS):
                    a, b = np.random.SeedSequence([5000 + d, seed, rp.FRACTIONS.index(f), ei, vi, di]).spawn(2)
                    fit = rp.allocate(tx, ty, sizes, eps, v, np.random.RandomState(a.generate_state(4)))
                    labels = np.random.default_rng(b).choice(2, size=n, p=fit["class_probabilities"])
                    k += int(len(np.unique(labels)) < 2)
                rows.append(dict(dataset=name, seed=seed, fraction=f, variant=v, epsilon=eps, collapsed=k,
                                 draws=DRAWS, predicted=theory[name, v, float(f), float(eps)]))
    print(f"done {name}", flush=True)

out = PAPERB / "results" / "collapse_independent_draws.csv"
with out.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

cond = {}
for r in rows:
    key = (r["dataset"], r["variant"], r["fraction"], r["epsilon"])
    c, n, p = cond.get(key, (0, 0, r["predicted"]))
    cond[key] = (c + r["collapsed"], n + r["draws"], p)
obs = np.array([c / n for c, n, p in cond.values()])
pred = np.array([p for c, n, p in cond.values()])
print(f"\nConditions: {len(cond)}   Pearson r (predicted vs observed, independent draws): {np.corrcoef(pred, obs)[0, 1]:.3f}")
tot = {}
for (d, v, f, e), (c, n, p) in cond.items():
    o, ex, nn = tot.get((d, v), (0, 0.0, 0))
    tot[d, v] = (o + c, ex + p * n, nn + n)
print(f'\n{"dataset":<16}{"var":<5}{"expected":>10}{"observed":>10}{"of":>8}')
for (d, v), (o, ex, nn) in sorted(tot.items()):
    print(f"{d:<16}{v:<5}{ex:>10.1f}{o:>10}{nn:>8}")
print("\nWrote", out)
