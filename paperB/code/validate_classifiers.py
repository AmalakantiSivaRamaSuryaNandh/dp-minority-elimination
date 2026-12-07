"""Check that run_paperB's local classifiers reproduce Paper 4's saved CKD real-only results."""
import csv
import sys
from pathlib import Path

import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPERB / "code"))
sys.path.insert(0, str(PAPERB.parent / "paper4" / "colab"))
from run_paperB import _local_metrics, _local_predict, _local_train
from run_mst_aim_colab import load_study

x, y, names, sizes, test, subsets = load_study()
saved = {}
with open(PAPERB.parent / "paper4" / "results" / "baseline_run_level.csv", encoding="utf-8-sig", newline="") as f:
    for r in csv.DictReader(f):
        if r["arm"] == "real_only":
            saved[int(r["seed"]), float(r["fraction"]), r["classifier"]] = float(r["brier"])

worst = {"LR": 0.0, "RF": 0.0}
for (seed, frac), ix in sorted(subsets.items()):
    for clf in ("LR", "RF"):
        b = _local_metrics(y[test], _local_predict(_local_train(x[ix], y[ix], clf, sizes, seed), x[test]))["brier"]
        d = abs(b - saved[seed, frac, clf])
        worst[clf] = max(worst[clf], d)
        print(f"seed {seed} frac {frac:<4} {clf}: local {b:.6f}  saved {saved[seed, frac, clf]:.6f}  diff {d:.2e}")
print(f"\nLargest difference: LR {worst['LR']:.2e}, RF {worst['RF']:.2e}")
