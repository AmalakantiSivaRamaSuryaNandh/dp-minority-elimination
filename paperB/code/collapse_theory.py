"""Predicted vs observed single-class synthetic samples (Papers 4 and B).
Class histogram noise: Laplace scale b = 2 / budget (replace-one sensitivity 2).
A: budget = eps/(F+1); B: budget = eps/2; C: no noise.
Class probabilities = (max(noisy, 0) + 0.5) normalised; n synthetic rows sampled.
Predicted P(single class) = E[p1^n + (1-p1)^n] over the noise (Monte Carlo).
Also reports P(noisy minority count <= 0) = 0.5 * exp(-m / b).
"""
import csv
import sys
from pathlib import Path

import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPERB / "code"))
import run_paperB as rp

DRAWS = 200_000
rng = np.random.default_rng(2026)


def predict(m0, m1, F, eps, variant):
    n = m0 + m1
    if variant == "C":
        c0, c1 = m0 + 0.5, m1 + 0.5
        p1 = c1 / (c0 + c1)
        return float(p1 ** n + (1 - p1) ** n), 0.0, float("nan")
    budget = eps / (F + 1) if variant == "A" else eps / 2
    b = 2.0 / budget
    L = rng.laplace(0.0, b, size=(DRAWS, 2))
    c0 = np.maximum(m0 + L[:, 0], 0) + 0.5
    c1 = np.maximum(m1 + L[:, 1], 0) + 0.5
    p1 = c1 / (c0 + c1)
    return float(np.mean(p1 ** n + (1 - p1) ** n)), float(0.5 * np.exp(-min(m0, m1) / b)), b


conditions = []
for f in rp.FRACTIONS:
    conditions.append(("ckd", 24, f, round(90 * f), round(150 * f)))
for name in rp.DATASETS:
    x, y, feats, sizes, _ = rp.load(name)
    tr, _, _ = rp.split_indices(y)
    n0, n1 = int((y[tr] == 0).sum()), int((y[tr] == 1).sum())
    for f in rp.FRACTIONS:
        m0, m1 = round(n0 * f), round(n1 * f)
        if min(m0, m1) >= rp.MIN_CLASS:
            conditions.append((name, len(sizes), f, m0, m1))

observed = {}
ckd_path = PAPERB.parent / "paper4" / "results" / "fallback_rates.csv"
with ckd_path.open(encoding="utf-8-sig", newline="") as fh:
    for r in csv.DictReader(fh):
        observed["ckd", r["variant"], float(r["fraction"]), float(r["epsilon"])] = (int(r["count"]), int(r["n"]))
run_level = PAPERB / "results" / "run_level.csv"
if run_level.exists():
    tally = {}
    with run_level.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["arm"] == "tstr" and r["classifier"] == "LR":
                k = (r["dataset"], r["variant"], float(r["fraction"]), float(r["epsilon"]))
                c, n = tally.get(k, (0, 0))
                tally[k] = (c + (r["synthetic_single_class"] == "True"), n + 1)
    observed.update(tally)

rows = []
for d, F, f, m0, m1 in conditions:
    for v in rp.VARIANTS:
        for eps in rp.EPSILONS:
            pred, elim, b = predict(m0, m1, F, eps, v)
            c, n = observed.get((d, v, f, eps), (None, None))
            rows.append(dict(dataset=d, F=F, fraction=f, m_minority=min(m0, m1), m_majority=max(m0, m1),
                             variant=v, epsilon=eps, laplace_scale=round(b, 3) if b == b else "",
                             p_minority_noisy_nonpositive=round(elim, 4), predicted_single_class=round(pred, 4),
                             observed_count=c if c is not None else "", observed_n=n if n is not None else "",
                             observed_rate=round(c / n, 4) if n else ""))

out = PAPERB / "results" / "collapse_theory_vs_observed.csv"
with out.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)

have = [r for r in rows if r["observed_n"] != ""]
print(f"Conditions: {len(rows)}  with observations: {len(have)}")
if have:
    p = np.array([r["predicted_single_class"] for r in have])
    o = np.array([r["observed_rate"] for r in have])
    print(f"Pearson r (predicted vs observed rate): {np.corrcoef(p, o)[0, 1]:.3f}")
    groups = {}
    for r in have:
        k = (r["dataset"], r["variant"])
        e, c, n = groups.get(k, (0.0, 0, 0))
        groups[k] = (e + r["predicted_single_class"] * r["observed_n"], c + r["observed_count"], n + r["observed_n"])
    print(f'\n{"dataset":<16}{"var":<5}{"expected":>10}{"observed":>10}{"of":>7}')
    for (d, v), (e, c, n) in sorted(groups.items()):
        print(f"{d:<16}{v:<5}{e:>10.1f}{c:>10}{n:>7}")
print("\nWrote", out)
