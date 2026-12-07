"""Agreement between predicted and observed collapse without trivial zeros: r, MAE, calibration slope."""
import collections, csv
from pathlib import Path
import numpy as np

RES = Path(__file__).resolve().parents[1] / "results"
cond = collections.defaultdict(lambda: [0, 0, 0.0])
with (RES / "collapse_independent_draws.csv").open(encoding="utf-8", newline="") as fh:
    for r in csv.DictReader(fh):
        c = cond[r["dataset"], r["variant"], r["fraction"], r["epsilon"]]
        c[0] += int(r["collapsed"]); c[1] += int(r["draws"]); c[2] = float(r["predicted"])
pred = np.array([v[2] for v in cond.values()]); obs = np.array([v[0] / v[1] for v in cond.values()])
for label, keep in (("all conditions", np.ones_like(pred, bool)), ("predicted >= 0.01", pred >= 0.01)):
    p, o = pred[keep], obs[keep]
    slope, intercept = np.polyfit(p, o, 1)
    print(f"{label:<20} n={keep.sum():>3}  r={np.corrcoef(p, o)[0, 1]:.3f}  MAE={np.mean(np.abs(p - o)):.4f}  "
          f"slope={slope:.3f}  intercept={intercept:+.4f}")
