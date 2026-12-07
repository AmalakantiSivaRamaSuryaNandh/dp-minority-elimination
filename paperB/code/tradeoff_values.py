#!/usr/bin/env python
"""Presence-absence trade-off values, computed only from results/consistency_sim3.csv.
False presence: probability that a synthetic sample of size n contains a label-1 record when the
training set has none (stress cell n1 = 0). Minority omission: probability that the sample has no
minority record at the true training counts. Smallest eligible fraction per dataset, s = 0.5, unless
stated. Writes tables/values_tradeoff.tex, tables/table_tradeoff.tex, tables/table_fractions.tex,
results/tradeoff_summary.csv and results/tradeoff_fractions.csv."""
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, TAB = ROOT / "results", ROOT / "tables"
CFG = json.loads((ROOT / "configs" / "phase1_config.json").read_text(encoding="utf-8"))
NAMES = {"ckd": "Chronic kidney disease", "heart_disease": "Heart disease", "heart_failure": "Heart failure",
         "ilpd": "Indian liver patient", "hepatitis": "Hepatitis", "cervical_cancer": "Cervical cancer"}
S = 0.5
v3 = pd.read_csv(RES / "consistency_sim3.csv")
D = list(CFG["datasets"])
st = v3[(v3.kind == "stress") & (v3.s == S) & (v3.n1 == 0)]
tr = v3[(v3.kind == "true") & (v3.s == S)]
trs = tr[tr.fraction == tr.groupby("dataset").fraction.transform("min")]
M = {}


def fp(d, e, est, al):
    return 1.0 - float(st[(st.dataset == d) & (st.eps == e) & (st.estimator == est) & (st.alloc == al)].p_no_label1.iloc[0])


def om(d, e, est, al):
    return float(trs[(trs.dataset == d) & (trs.eps == e) & (trs.estimator == est) & (trs.alloc == al)].p_no_minority.iloc[0])


def cnt(f):
    return str(sum(bool(f(d)) for d in D))


ARMS = [("E0_original", "A", "O"), ("E3_ivw", "A", "P"), ("E4_scalar_ivw", "A", "SP"), ("E0_original", "f0.20", "O$_{.2}$")]
rows = []
for d in D:
    for e in (1.0, 4.0):
        r = {"dataset": d, "eps": e, "fp_exact_nonprivate": fp(d, e, "C_oracle_nonprivate", "A")}
        for est, al, tag in ARMS:
            r[f"fp_{tag}"] = fp(d, e, est, al)
            r[f"omit_{tag}"] = om(d, e, est, al)
        rows.append(r)
pd.DataFrame(rows).to_csv(RES / "tradeoff_summary.csv", index=False)
for e, w in ((1.0, "One"), (4.0, "Four")):
    M[f"fpLowerPoolEps{w}"] = cnt(lambda d: fp(d, e, "E3_ivw", "A") < fp(d, e, "E0_original", "A"))
    M[f"fpLowerScalarPoolEps{w}"] = cnt(lambda d: fp(d, e, "E4_scalar_ivw", "A") < fp(d, e, "E0_original", "A"))
    M[f"bothBetterPoolEps{w}"] = cnt(lambda d: fp(d, e, "E3_ivw", "A") < fp(d, e, "E0_original", "A")
                                     and om(d, e, "E3_ivw", "A") < om(d, e, "E0_original", "A"))
    M[f"tradePoolEps{w}"] = cnt(lambda d: fp(d, e, "E3_ivw", "A") < fp(d, e, "E0_original", "A")
                                and om(d, e, "E3_ivw", "A") > om(d, e, "E0_original", "A"))
    M[f"fpLowerReallocEps{w}"] = cnt(lambda d: fp(d, e, "E0_original", "f0.20") < fp(d, e, "E0_original", "A"))
    M[f"bothBetterReallocEps{w}"] = cnt(lambda d: fp(d, e, "E0_original", "f0.20") < fp(d, e, "E0_original", "A")
                                        and om(d, e, "E0_original", "f0.20") < om(d, e, "E0_original", "A"))
    M[f"ckdFpOrig{w}"] = f"{fp('ckd', e, 'E0_original', 'A'):.3f}"
    M[f"ckdFpPool{w}"] = f"{fp('ckd', e, 'E3_ivw', 'A'):.3f}"
    M[f"ckdFpRealloc{w}"] = f"{fp('ckd', e, 'E0_original', 'f0.20'):.3f}"
ex = [fp(d, 1.0, "C_oracle_nonprivate", "A") for d in D]
M["fpExactMin"], M["fpExactMax"] = f"{min(ex):.2f}", f"{max(ex):.2f}"
n_ckd = int(trs[trs.dataset == "ckd"].n.iloc[0])
v = 0.5 ** n_ckd
k = math.floor(math.log10(v))
M["constHalfOmitCkd"] = f"${v / 10 ** k:.0f}\\times 10^{{{k}}}$"
M["postSeBound"] = f"{0.5 / math.sqrt(1000):.3f}"
fr_rows = []
for d in D:
    F = len(CFG["datasets"][d]["domains"])
    for fr in sorted(tr[tr.dataset == d].fraction.unique()):
        g = tr[(tr.dataset == d) & (tr.fraction == fr) & (tr.alloc == "A")]
        n, n1 = int(g.n.iloc[0]), int(g.n1.iloc[0])
        m = min(n1, n - n1)
        r = {"dataset": d, "fraction": fr, "n": n, "m": m}
        for e in (1, 4):
            r[f"x_{e}"] = m * e / (2 * (F + 1))
            for est, tag in (("E0_original", "O"), ("E3_ivw", "P")):
                h = g[(g.eps == float(e)) & (g.estimator == est)]
                r[f"omit_{tag}_{e}"] = float(h.p_no_minority.iloc[0])
                r[f"rrmse_{tag}_{e}"] = float(h.rmse_count.iloc[0]) / n
        fr_rows.append(r)
fs = pd.DataFrame(fr_rows)
fs.to_csv(RES / "tradeoff_fractions.csv", index=False)
M["nConfigs"] = str(len(fs))
for e, w in ((1, "One"), (4, "Four")):
    M[f"fracWorseOmitPoolEps{w}"] = str(int((fs[f"omit_P_{e}"] > fs[f"omit_O_{e}"]).sum()))
    M[f"fracBetterRmsePoolEps{w}"] = str(int((fs[f"rrmse_P_{e}"] < fs[f"rrmse_O_{e}"]).sum()))
hdr = r"Exact & O & P & SP & O$_{.2}$ & O & P & SP & O$_{.2}$"
L = [r"\begin{tabular}{llrrrrrrrrr}", r"\toprule",
     r"Configuration & $\varepsilon$ & \multicolumn{5}{c}{False presence (absent class)} & \multicolumn{4}{c}{Minority omission (present class)} \\",
     r"\cmidrule(lr){3-7}\cmidrule(lr){8-11}", f"& & {hdr} \\\\", r"\midrule"]
for r in rows:
    cells = [f"{r['fp_exact_nonprivate']:.2f}"] + [f"{r['fp_' + t]:.2f}" for _, _, t in ARMS] + [f"{r['omit_' + t]:.2f}" for _, _, t in ARMS]
    L.append(f"{NAMES[r['dataset']] if r['eps'] == 1.0 else ''} & {r['eps']:g} & " + " & ".join(cells) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
(TAB / "table_tradeoff.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
L = [r"\begin{tabular}{lrrrrrrrrrrrr}", r"\toprule",
     r"Configuration & Fraction & $n$ & $m$ & \multicolumn{2}{c}{$x$} & \multicolumn{2}{c}{Omission, $\varepsilon=1$} & \multicolumn{2}{c}{Omission, $\varepsilon=4$} & \multicolumn{2}{c}{RMSE$/n$, $\varepsilon=1$} \\",
     r"& & & & $\varepsilon=1$ & $\varepsilon=4$ & O & P & O & P & O & P \\", r"\midrule"]
for _, r in fs.iterrows():
    L.append(f"{NAMES[r.dataset]} & {100 * r.fraction:.0f}\\% & {int(r.n)} & {int(r.m)} & {r.x_1:.2f} & {r.x_4:.2f} & "
             f"{r.omit_O_1:.3f} & {r.omit_P_1:.3f} & {r.omit_O_4:.3f} & {r.omit_P_4:.3f} & {r.rrmse_O_1:.3f} & {r.rrmse_P_1:.3f} \\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(TAB / "table_fractions.tex").write_text("\n".join(L) + "\n", encoding="utf-8")
(TAB / "values_tradeoff.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(M.items())) + "\n", encoding="utf-8")
for k, v in sorted(M.items()):
    print(f"  {k} = {v}")
