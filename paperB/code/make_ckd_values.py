"""Macros: CKD common-pipeline rerun vs original run (collapse counts; AUROC differences paired by data seed)."""
import collections, csv, math
from pathlib import Path
import numpy as np
from scipy.stats import t as tdist

PAPERB = Path(__file__).resolve().parents[1]
P4 = PAPERB.parent / "paper4"
M = {}


def read(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


new = read(PAPERB / "results" / "ckd_unified_run_level.csv")
old = read(P4 / "results" / "allocation_replicated.csv")


def collapse(rs):
    c = collections.Counter()
    for r in rs:
        if r["classifier"] == "LR" and r["arm"] == "tstr":
            c[r["variant"]] += str(r["synthetic_single_class"]) == "True"
    return c


def per_seed(rs):
    d = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rs:
        if r["classifier"] == "LR" and r["arm"] == "tstr" and float(r["fraction"]) in (0.1, 0.25) and float(r["epsilon"]) in (1.0, 4.0):
            d[r["variant"], float(r["fraction"]), float(r["epsilon"])][r["seed"]].append(float(r["auroc"]))
    return d


cn, co = collapse(new), collapse(old)
for v in "ABC":
    M[f"ckdUni{v}"], M[f"ckdOrig{v}"] = cn[v], co[v]
pn, po = per_seed(new), per_seed(old)
cells = []
for k in pn:
    seeds = sorted(set(pn[k]) & set(po[k]))
    d = np.array([np.mean(pn[k][s]) - np.mean(po[k][s]) for s in seeds])
    gap = abs(np.mean([np.mean(v) for v in pn[k].values()]) - np.mean([np.mean(v) for v in po[k].values()]))
    t = abs(d.mean()) / (d.std(ddof=1) / math.sqrt(len(d)))
    p = 2 * (1 - tdist.cdf(t, df=len(d) - 1))
    cells.append((gap, t, p, k))
cells.sort(reverse=True)
gap, t, p, (v, f, e) = cells[0]
M["ckdAucMaxDiff"] = f"{gap:.2f}"
M["ckdAucMaxDiffT"] = f"{t:.1f}"
M["ckdAucMaxDiffPadj"] = f"{min(1.0, p * len(cells)):.2f}"
M["ckdAucNCells"] = len(cells)
M["ckdAucNWithin"] = sum(c[0] <= 0.05 for c in cells)
M["ckdAucMaxCell"] = f"allocation {v} at the {int(f * 100)}\\% fraction and $\\varepsilon={e:g}$"
(PAPERB / "tables" / "values_ckd.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n", encoding="utf-8")
for k, val in M.items():
    print(f"{k} = {val}")
print("all cells (gap, t, unadjusted p):", [(round(c[0], 3), round(c[1], 1), round(c[2], 3)) for c in cells])
