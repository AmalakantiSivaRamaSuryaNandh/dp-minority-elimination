#!/usr/bin/env python
"""Preprint values not produced by phase1_finalize.py, computed from saved outputs or exact
formulas: tolerance-based quadrature agreement, pipeline comparison summary, exact CKD values
(synthetic size, smoothing, conditional minority share), standard deviations of class-count
estimates, stress-cell sequence, fallback frequency, posterior false presence and estimator
comparisons. Writes tables/values_preprint.tex.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from phase1_finalize import clipped_grid, exact_omission  # noqa: E402

ROOT = HERE.parent
RES, TAB = ROOT / "results", ROOT / "tables"
CFG = json.loads((ROOT / "configs" / "phase1_config.json").read_text(encoding="utf-8"))
LC = {"ckd": "chronic kidney disease", "heart_disease": "heart disease", "heart_failure": "heart failure",
      "ilpd": "Indian liver patient", "hepatitis": "hepatitis", "cervical_cancer": "cervical cancer"}
M = {}

q = pd.read_csv(RES / "quadrature_validation.csv")
ab = q[q.variant != "C"]
d1 = (ab.mc_no_pos - ab.exact_no_pos).abs()
d0 = (ab.mc_no_neg - ab.exact_no_neg).abs()
ok = np.r_[(d1 <= 4 * ab.se_no_pos + 1e-4).values, (d0 <= 4 * ab.se_no_neg + 1e-4).values]
M["quadComparisons"] = str(ok.size)
M["quadAgree"] = str(int(ok.sum()))
M["quadMaxAbsDiff"] = f"{max(d1.max(), d0.max()):.4f}"
print(f"[a] quadrature vs Monte Carlo: {int(ok.sum())}/{ok.size} within 4 SE + 1e-4; max |diff| = {max(d1.max(), d0.max()):.4f}")

agg = pd.read_csv(RES / "collapse_exact_vs_observed.csv")
r = agg.loc[agg.z.abs().idxmax()]
M["collObsMaxZ"] = f"{r.z:.2f}"
M["collObsMaxCell"] = f"{LC[r.dataset]}, allocation {r.variant}"
M["collObsN"] = str(len(agg))
M["collObsBonfP"] = f"{min(1.0, math.erfc(abs(r.z) / math.sqrt(2)) * len(agg)):.2f}"
ci = pd.read_csv(RES / "collapse_independent_draws.csv")
look = q.set_index(["dataset", "fraction", "eps", "variant"]).exact_single
ci["exact"] = [look.get(k, np.nan) for k in zip(ci.dataset.astype(str), ci.fraction.astype(float),
                                               ci.epsilon.astype(float), ci.variant.astype(str))]
pred = ci.predicted / ci.draws if ci.predicted.max() > 1 else ci.predicted
dev = ci.assign(d=(pred - ci.exact).abs()).groupby(["dataset", "fraction"]).d.max()
print("[b] max |pipeline prediction (saved) - exact| by dataset and fraction (checks the class counts used):")
print(dev.round(4).to_string())


def counts(name, fr):
    c = CFG["datasets"][name]["fractions"][fr]
    return int(c["n"]), int(c["n_pos"])


def cond_share(nmaj, bb, s=0.5):
    z, w = clipped_grid(nmaj, bb)
    return float(w @ (s / (z + 2 * s)))


n, npos = counts("ckd", "0.1")
F = len(CFG["datasets"]["ckd"]["domains"])
b = 2.0 * (F + 1)
m, Mj = min(npos, n - npos), max(npos, n - npos)
M["ckdClipExact"] = f"{0.5 * math.exp(-m / b):.2f}"
for mult, w in ((1, "One"), (5, "Five"), (20, "Twenty")):
    a1, a0 = exact_omission(npos, n - npos, b, 0.5, mult * n)
    M[f"ckdSingle{w}X"] = f"{a1 + a0:.2f}"
for s, w in ((0.1, "Low"), (0.5, "Mid"), (1.0, "High")):
    a1, a0 = exact_omission(npos, n - npos, b, s, n)
    M[f"ckdSingleSmooth{w}"] = f"{a1 + a0:.2f}"
M["ckdCondShare"] = f"{cond_share(Mj, b):.2f}"
M["ckdMinShare"] = f"{m / n:.3f}"
M["ckdOracleFalsePresence"] = f"{1 - (1 - 0.5 / (n + 1.0)) ** n:.2f}"
cn, cpos = counts("cervical_cancer", "0.1")
Fc = len(CFG["datasets"]["cervical_cancer"]["domains"])
M["cervCondShare"] = f"{cond_share(max(cpos, cn - cpos), 2.0 * (Fc + 1)):.2f}"
M["cervMinShare"] = f"{min(cpos, cn - cpos) / cn:.2f}"
inv = sum(1.0 / d for d in CFG["datasets"]["ckd"]["domains"])
M["ckdSdRaw"] = f"{math.sqrt(2) * b:.2f}"
M["ckdSdRecon"] = f"{b:.2f}"
M["ckdSdPooled"] = f"{b / math.sqrt(1 + inv):.2f}"
M["ckdSdScalarPooled"] = f"{b / math.sqrt(2 + inv):.2f}"

v3 = pd.read_csv(RES / "consistency_sim3.csv")
st = v3[(v3.kind == "stress") & (v3.dataset == "ckd") & (v3.alloc == "A") & (v3.eps == 1.0) & (v3.s == 0.5)
        & (v3.estimator == "E0_original")].sort_values("n1")
seq = [f"{x:.2f}" for x in st.p_no_label1]
M["ckdStressSeq"] = ", ".join(seq[:-1]) + " and " + seq[-1]
M["ckdStressBound"] = f"{math.exp(-1.0) * st.p_no_label1.iloc[0]:.2f}"
fb = v3[(v3.estimator == "E0_original") & (v3.s == 0.0)]
M["fallbackMean"] = f"{fb.fallback_rate.mean():.3f}"
M["fallbackMax"] = f"{fb.fallback_rate.max():.2f}"
post = v3[(v3.kind == "stress") & (v3.n1 == 0) & (v3.eps == 1.0) & (v3.s == 0.5) & (v3.alloc == "A")
          & (v3.estimator == "E5_mean_unif")].p_no_label1.max()
M["postAbsentText"] = "below 0.001" if post < 0.0005 else f"at most {post:.3f}"
M["omitSeBound"] = f"{0.5 / math.sqrt(20000):.4f}"

cs = pd.read_csv(RES / "phase1_class_summary.csv")


def g(d, e, est, al, col):
    return float(cs[(cs.dataset == d) & (cs.eps == e) & (cs.estimator == est) & (cs.alloc == al)][col].iloc[0])


D = list(CFG["datasets"])
diff3 = [g(d, 1.0, "E3_ivw", "A", "p_no_minority") - g(d, 1.0, "E0_original", "A", "p_no_minority") for d in D]
diff4 = [g(d, 1.0, "E4_scalar_ivw", "A", "p_no_minority") - g(d, 1.0, "E0_original", "A", "p_no_minority") for d in D]
M["poolOmitMinDiffEThree"] = f"{min(diff3):.3f}"
M["poolOmitMinDiffEFour"] = f"{min(x for x in diff4 if x > 0):.3f}" if any(x > 0 for x in diff4) else "--"
M["poolEFourException"] = ", ".join(LC[d] for d, x in zip(D, diff4) if x <= 0) or "none"
M["poolBetterRmseEpsFourEThree"] = str(sum(g(d, 4.0, "E3_ivw", "A", "rmse_count") < g(d, 4.0, "E0_original", "A", "rmse_count") for d in D))
exc = [d for d in D if not g(d, 1.0, "E0_original", "f0.20", "p_no_minority") < g(d, 1.0, "E0_original", "A", "p_no_minority")]
M["reallocExcName"] = ", ".join(LC[d] for d in exc) or "none"
M["reallocExcA"] = f"{g(exc[0], 1.0, 'E0_original', 'A', 'p_no_minority'):.3f}" if exc else "--"
M["reallocExcF"] = f"{g(exc[0], 1.0, 'E0_original', 'f0.20', 'p_no_minority'):.3f}" if exc else "--"
full = v3[(v3.kind == "true") & (v3.dataset == "ckd") & (v3.fraction == 1.0) & (v3.alloc == "A") & (v3.s == 0.5)]
for e, w in ((1.0, "One"), (4.0, "Four")):
    M[f"ckdFullRmseOrig{w}"] = f"{float(full[(full.eps == e) & (full.estimator == 'E0_original')].rmse_count.iloc[0]):.1f}"
    M[f"ckdFullRmsePool{w}"] = f"{float(full[(full.eps == e) & (full.estimator == 'E3_ivw')].rmse_count.iloc[0]):.1f}"
(TAB / "values_preprint.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n",
                                         encoding="utf-8")
for k, v in sorted(M.items()):
    print(f"  {k} = {v}")
