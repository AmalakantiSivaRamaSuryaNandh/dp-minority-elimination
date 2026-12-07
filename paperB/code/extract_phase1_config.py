"""Write configs/phase1_config.json: real feature-domain sizes and exact training class counts
(label 1 = positive class) for all six datasets.
Five datasets: run_paperB.load (domain sizes) and results/run_level.csv (train_rows, train_pos).
CKD: domains from paper4/colab/data/bins.json with the run_paperB size rule; counts from saved
common-pipeline result files that record n and the minority (or positive) count per fraction.
Derived files (consistency_sim*, quadrature*, phase1*) are excluded to avoid circularity.
"""
import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
import run_paperB as rp  # noqa: E402


def counts_from(df):
    out = {}
    for f, g in df.groupby("fraction"):
        pairs = sorted(set(zip(g.train_rows.astype(int), g.train_pos.astype(int))))
        out[str(float(f))] = {"n": pairs[0][0], "n_pos": pairs[0][1], "distinct_pairs_across_seeds": len(pairs)}
    return out


def ckd_candidates():
    found = {}
    for f in sorted((ROOT / "results").glob("*.csv")):
        if f.stat().st_size > 3_000_000 or f.name.startswith(("consistency_sim", "quadrature", "phase1", "collapse_exact")):
            continue
        d = pd.read_csv(f)
        if not {"dataset", "fraction"} <= set(d.columns):
            continue
        d = d[d.dataset.astype(str).str.lower().str.contains("ckd|kidney", regex=True)]
        ncol = next((c for c in ("n", "train_rows", "n_train") if c in d.columns), None)
        mcol = next((c for c in ("train_pos", "nmin", "m_minority", "n_min") if c in d.columns), None)
        if d.empty or mcol is None:
            continue
        for fr, g in d.groupby(d.fraction.astype(float)):
            found.setdefault(fr, []).append((f.name, ncol, sorted(set(g[ncol].astype(int))) if ncol else [],
                                             mcol, sorted(set(g[mcol].astype(int)))))
    return found


cfg = {"label_1": "positive class as coded by the pipeline", "datasets": {}}
bins = json.loads((ROOT.parent / "paper4" / "colab" / "data" / "bins.json").read_text(encoding="utf-8"))
ckd = {"features": list(bins["numeric"]) + list(bins["categorical"]),
       "domains": [len(v) for v in bins["numeric"].values()] + [len(v) + 2 for v in bins["categorical"].values()],
       "domain_source": "paper4/colab/data/bins.json (run_paperB size rule)", "fractions": {}, "count_source": {}}
cands = ckd_candidates()
for fr in (0.1, 0.25, 0.5, 1.0):
    for c in cands.get(fr, []):
        print(f"CKD candidate {fr}: {c}")
    pick = next((c for c in cands.get(fr, []) if c[1] and len(c[2]) == 1 and len(c[4]) == 1), None)
    if pick is None:
        pick = next((c for c in cands.get(fr, []) if len(c[4]) == 1), None)
    if pick is None:
        raise SystemExit(f"CKD fraction {fr}: no saved source with a unique count; stop and inspect")
    n = pick[2][0] if pick[2] else int(round(240 * fr))
    m = pick[4][0]
    n_pos = m if pick[3] == "train_pos" else n - m
    if pick[3] != "train_pos" and not m < n - m:
        raise SystemExit(f"CKD fraction {fr}: minority count {m} is not the minority of n={n}")
    ckd["fractions"][str(fr)] = {"n": n, "n_pos": n_pos}
    ckd["count_source"][str(fr)] = f"{pick[0]} ({pick[3]}" + ("" if pick[2] else "; n assumed 240*fraction") + ")"
cfg["datasets"]["ckd"] = ckd
rl = pd.read_csv(ROOT / "results" / "run_level.csv", usecols=["dataset", "fraction", "train_rows", "train_pos"])
for name in rp.DATASETS:
    x, y, feats, sizes, stats = rp.load(name)
    cfg["datasets"][name] = {"features": list(feats), "domains": [int(s) for s in sizes],
                             "domain_source": "run_paperB.load", "fractions": counts_from(rl[rl.dataset == name]),
                             "count_source": "results/run_level.csv"}
(ROOT / "configs").mkdir(exist_ok=True)
(ROOT / "configs" / "phase1_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
for name, d in cfg["datasets"].items():
    fr = ", ".join(f"{k}: n={v['n']} pos={v['n_pos']}" + ("" if v.get("distinct_pairs_across_seeds", 1) == 1 else " (VARIES)")
                   for k, v in sorted(d["fractions"].items(), key=lambda t: float(t[0])))
    print(f"{name:<16} F={len(d['domains']):>2}  sum(1/d)={sum(1 / k for k in d['domains']):.3f}  {fr}  [{d['count_source']}]")
