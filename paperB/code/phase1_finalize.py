#!/usr/bin/env python
"""Paper B, phase 1 finalisation: preprint outputs from saved phase-1 v3 results.

1. Class-presence lower bound for any eps-DP synthesizer under replace-one adjacency:
     q_{k+1} >= max(exp(-eps) q_k, 1 - exp(eps) (1 - q_k)),  q_0 >= 1 - beta,
   q_k = P(no label-1 record | k label-1 records). Group privacy of the eps-DP tradeoff
   function (Dong, Roth and Su 2022, Sec. 2.5); hypothesis-testing view of DP (Wasserman
   and Zhou 2010; Kairouz, Oh and Viswanath 2015, 2017). Compared with exp(-k eps)(1-beta).
   Attainability: a count-based mechanism with these q_k satisfies every neighbour ratio.
2. All four pairwise eps-DP constraints for the absence event on every v3 stress cell,
   with Monte Carlo tolerance (necessary conditions only; not a privacy proof).
3. Exact omission and single-class probabilities of the original mechanism by quadrature
   with exact Laplace cell masses; validated against independent Monte Carlo (200,000 draws
   per condition) and against the pipeline's independent-draw collapse counts.
4. Minority omission, majority omission and single-class summaries; pooling and
   reallocation counts; LaTeX tables and value macros (tables/values_phase1.tex).
"""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RES, TAB, FIG = ROOT / "results", ROOT / "tables", ROOT / "figures"
CFG = json.loads((ROOT / "configs" / "phase1_config.json").read_text(encoding="utf-8"))
NAMES = {"ckd": "Chronic kidney disease", "heart_disease": "Heart disease", "heart_failure": "Heart failure",
         "ilpd": "Indian liver patient", "hepatitis": "Hepatitis", "cervical_cancer": "Cervical cancer"}
EPS = [0.5, 1.0, 2.0, 4.0, 8.0]
S = 0.5
MAC = {}


def mac(name, value):
    MAC[name] = value


def presence_bounds(eps, beta, kmax):
    rec, grp = [1.0 - beta], [1.0 - beta]
    for k in range(1, kmax + 1):
        rec.append(max(math.exp(-eps) * rec[-1], 1.0 - math.exp(eps) * (1.0 - rec[-1])))
        grp.append(math.exp(-k * eps) * (1.0 - beta))
    return rec, grp


def attainable(q, eps):
    lo, hi = math.exp(-eps) - 1e-12, math.exp(eps) + 1e-12
    return all(lo <= r <= hi for a, b in zip(q[:-1], q[1:])
               for r in (b / a, a / b, (1 - b) / (1 - a), (1 - a) / (1 - b)))


def part1():
    rows = []
    for eps in (0.5, 1.0, 2.0, 4.0):
        rec, grp = presence_bounds(eps, 0.05, 5)
        ok = attainable(rec, eps)
        rows += [dict(eps=eps, beta=0.05, k=k, recursive=rec[k], group=grp[k], attainable=ok) for k in range(1, 6)]
    df = pd.DataFrame(rows)
    df.to_csv(RES / "presence_bound.csv", index=False)
    r1 = df[df.eps == 1.0].set_index("k")
    target = {1: 0.8641, 2: 0.6305, 3: 0.2320}
    ok_target = all(abs(r1.recursive[k] - v) < 5e-5 for k, v in target.items())
    for k, w in ((1, "One"), (2, "Two"), (3, "Three")):
        mac(f"pbRec{w}", f"{r1.recursive[k]:.2f}")
        mac(f"pbGrp{w}", f"{r1.group[k]:.2f}")
    lines = [r"\begin{tabular}{lrrrr}", r"\toprule", r"$\varepsilon$ & $k=1$ & $k=2$ & $k=3$ & $k=4$ \\", r"\midrule"]
    for eps in (0.5, 1.0, 2.0, 4.0):
        g = df[df.eps == eps].set_index("k")
        lines.append(f"{eps:g} & " + " & ".join(f"{g.recursive[k]:.3f} ({g.group[k]:.3f})" for k in range(1, 5)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_presence_bound.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[1] {'PASS' if ok_target else 'FAIL'} recursive bound eps=1, beta=0.05: "
          f"{[round(r1.recursive[k], 4) for k in (1, 2, 3)]}; group bound {[round(r1.group[k], 4) for k in (1, 2, 3)]}; "
          f"attainable by a count-based mechanism: {bool(df.attainable.all())}")


def part2(v3):
    st = v3[(v3.kind == "stress") & (v3.estimator != "C_oracle_nonprivate")]
    key = ["dataset", "alloc", "eps", "s", "estimator"]
    q = st.pivot_table(index=key, columns="n1", values="p_no_label1")
    se = st.pivot_table(index=key, columns="n1", values="se_no_label1")
    checks, viol, zs = 0, 0, []
    for idx in q.index:
        lo = math.exp(-idx[2])
        for k in range(3):
            a, b = q.loc[idx, k], q.loc[idx, k + 1]
            t = math.hypot(se.loc[idx, k], se.loc[idx, k + 1])
            for c in (b - lo * a, a - lo * b, (1 - b) - lo * (1 - a), (1 - a) - lo * (1 - b)):
                checks += 1
                z = c / t if t > 0 else (math.inf if c >= -1e-12 else -math.inf)
                zs.append(z)
                viol += z < -3
    mac("dpChecks", f"{checks:,}".replace(",", "{,}"))
    mac("dpViolations", str(viol))
    print(f"[2] pairwise eps-DP constraints (absence event, stress cells): {checks} checks, {viol} below -3 SE, "
          f"smallest standardized slack {min(zs):.2f} (necessary conditions only)")


def lap_cdf(x, b):
    x = np.asarray(x, dtype=float)
    return np.where(x < 0, 0.5 * np.exp(np.minimum(x, 0.0) / b), 1.0 - 0.5 * np.exp(-np.maximum(x, 0.0) / b))


def clipped_grid(c, b, K=2000, width=40.0):
    top = c + width * b
    if c > 0:
        k1 = max(int(K * c / top), 50)
        edges = np.unique(np.concatenate([np.linspace(0.0, c, k1), np.linspace(c, top, K)]))
    else:
        edges = np.linspace(0.0, top, K)
    cdf = lap_cdf(edges - c, b)
    return (np.concatenate([[0.0], 0.5 * (edges[:-1] + edges[1:])]),
            np.concatenate([[float(lap_cdf(-c, b))], np.diff(cdf)]))


def exact_omission(n1, n0, b, s, N):
    z1, w1 = clipped_grid(n1, b)
    z0, w0 = clipped_grid(n0, b)
    p = (z1[:, None] + s) / (z1[:, None] + z0[None, :] + 2 * s)
    return float(w1 @ np.exp(N * np.log1p(-p)) @ w0), float(w1 @ np.exp(N * np.log(p)) @ w0)


def mc_omission(n1, n0, b, s, N, R, rng):
    z1 = np.maximum(n1 + rng.laplace(0.0, b, R), 0.0)
    z0 = np.maximum(n0 + rng.laplace(0.0, b, R), 0.0)
    p = (z1 + s) / (z1 + z0 + 2 * s)
    a, c = np.exp(N * np.log1p(-p)), np.exp(N * np.log(p))
    return a.mean(), a.std() / math.sqrt(R), c.mean(), c.std() / math.sqrt(R)


def part3():
    rng = np.random.default_rng(20261209)
    rows = []
    for name, dc in CFG["datasets"].items():
        F = len(dc["domains"])
        for fr, c in sorted(dc["fractions"].items(), key=lambda t: float(t[0])):
            n, n1 = int(c["n"]), int(c["n_pos"])
            n0, m, M = n - n1, min(n1, n - n1), max(n1, n - n1)
            for eps in EPS:
                base = dict(dataset=name, fraction=float(fr), n=n, n_pos=n1, eps=eps)
                for var, b in (("A", 2.0 * (F + 1) / eps), ("B", 4.0 / eps)):
                    e1, e0 = exact_omission(n1, n0, b, S, n)
                    m1, s1, m0, s0 = mc_omission(n1, n0, b, S, n, 200000, rng)
                    heur = (0.5 * math.exp(-m / b) * (1 - S / (M + 2 * S)) ** n
                            + 0.5 * math.exp(-M / b) * (1 - S / (m + 2 * S)) ** n)
                    rows.append(dict(base, variant=var, b=b, exact_no_pos=e1, exact_no_neg=e0, exact_single=e1 + e0,
                                     mc_no_pos=m1, se_no_pos=s1, mc_no_neg=m0, se_no_neg=s0,
                                     z_no_pos=(m1 - e1) / s1 if s1 > 0 else 0.0,
                                     z_no_neg=(m0 - e0) / s0 if s0 > 0 else 0.0, heuristic_single=heur))
                pc = (n1 + S) / (n + 2 * S)
                rows.append(dict(base, variant="C", b=0.0, exact_no_pos=(1 - pc) ** n, exact_no_neg=pc ** n,
                                 exact_single=(1 - pc) ** n + pc ** n, z_no_pos=0.0, z_no_neg=0.0))
    q = pd.DataFrame(rows)
    q.to_csv(RES / "quadrature_validation.csv", index=False)
    ab = q[q.variant != "C"]
    zmax = float(np.nanmax(np.abs(np.r_[(ab.mc_no_pos - ab.exact_no_pos) / (ab.se_no_pos + 2.5e-5), (ab.mc_no_neg - ab.exact_no_neg) / (ab.se_no_neg + 2.5e-5)])))
    dmax = float(np.nanmax(np.abs(ab.mc_no_pos + ab.mc_no_neg - ab.exact_single)))
    herr = float(np.nanmax(np.abs(ab.heuristic_single - ab.exact_single)))
    mac("quadNConditions", str(len(ab)))
    mac("quadMaxZ", f"{zmax:.1f}")
    mac("quadMaxDiff", f"{dmax:.4f}")
    mac("heurMaxErr", f"{herr:.3f}")
    print(f"[3] {'PASS' if zmax < 4.5 else 'FAIL'} quadrature vs independent Monte Carlo: {len(ab)} conditions x 2 labels, "
          f"max |z| = {zmax:.2f}, max |diff| (single-class) = {dmax:.4f}; heuristic max error = {herr:.3f}")
    ci = pd.read_csv(RES / "collapse_independent_draws.csv")
    print("    collapse_independent_draws.csv columns:", list(ci.columns))
    need = {"dataset", "fraction", "variant", "epsilon", "collapsed"}
    if not need <= set(ci.columns):
        print("    SKIPPED pipeline comparison; missing columns", need - set(ci.columns))
        return
    dcol = next((c for c in ("draws", "n_draws", "fits") if c in ci.columns), None)
    if dcol:
        ci["draws_used"] = ci[dcol]
    else:
        ci["draws_used"] = 50 if ci.collapsed.max() > 1 else 1
        print(f"    no draws column; assuming {int(ci.draws_used.iloc[0])} draws per row")
    look = q.set_index(["dataset", "fraction", "eps", "variant"]).exact_single
    ci["pi"] = [look.get(k, np.nan) for k in zip(ci.dataset.astype(str), ci.fraction.astype(float),
                                                ci.epsilon.astype(float), ci.variant.astype(str))]
    if ci.pi.isna().any():
        print(f"    {int(ci.pi.isna().sum())} rows unmatched; dataset names in file: {sorted(ci.dataset.astype(str).unique())}")
    ci = ci.dropna(subset=["pi"])
    ci["E"], ci["V"] = ci.draws_used * ci.pi, ci.draws_used * ci.pi * (1 - ci.pi)
    agg = ci.groupby(["dataset", "variant"]).agg(O=("collapsed", "sum"), fits=("draws_used", "sum"),
                                                 E=("E", "sum"), V=("V", "sum")).reset_index()
    agg["z"] = (agg.O - agg.E) / np.sqrt(agg.V.where(agg.V > 0))
    agg.to_csv(RES / "collapse_exact_vs_observed.csv", index=False)
    print(agg.round(2).to_string(index=False))
    mac("collObsMaxAbsZ", f"{float(np.nanmax(np.abs(agg.z))):.1f}")
    lines = [r"\begin{tabular}{lrrr}", r"\toprule", r"Dataset & A & B & C \\", r"\midrule"]
    for name in CFG["datasets"]:
        cells = []
        for v in ("A", "B", "C"):
            r = agg[(agg.dataset == name) & (agg.variant == v)]
            cells.append("--" if r.empty else f"{int(r.O.iloc[0])}/{int(r.fits.iloc[0])} ({r.E.iloc[0]:.0f})")
        lines.append(f"{NAMES.get(name, name)} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_collapse_exact.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def part4(v3):
    tr = v3[(v3.kind == "true") & (v3.s == S)].copy()
    tr["p_no_majority"] = np.where(tr.minority_label == 1, tr.p_no_label0, tr.p_no_label1)
    sm = tr[tr.fraction == tr.groupby("dataset").fraction.transform("min")]
    arms = [("E0_original", "A"), ("E3_ivw", "A"), ("E4_scalar_ivw", "A"), ("E0_original", "f0.20"), ("E4_scalar_ivw", "f0.20")]
    keep = sm[[(e, a) in arms for e, a in zip(sm.estimator, sm.alloc)]]
    keep[["dataset", "fraction", "n", "eps", "estimator", "alloc", "rmse_count", "mae_count", "bias_count", "mae_prop",
          "p_no_minority", "p_no_majority", "p_single_class"]].to_csv(RES / "phase1_class_summary.csv", index=False)

    def v(d, e, est, al, col):
        return float(sm[(sm.dataset == d) & (sm.eps == e) & (sm.estimator == est) & (sm.alloc == al)][col].iloc[0])

    D = list(CFG["datasets"])

    def cnt(f):
        return str(sum(bool(f(d)) for d in D))

    mac("nPhaseOneDatasets", str(len(D)))
    for est, w in (("E3_ivw", "EThree"), ("E4_scalar_ivw", "EFour")):
        mac(f"poolWorseOmitEpsOne{w}", cnt(lambda d: v(d, 1.0, est, "A", "p_no_minority") > v(d, 1.0, "E0_original", "A", "p_no_minority")))
        mac(f"poolWorseRmseEpsOne{w}", cnt(lambda d: v(d, 1.0, est, "A", "rmse_count") > v(d, 1.0, "E0_original", "A", "rmse_count")))
        mac(f"poolBetterOmitEpsFour{w}", cnt(lambda d: v(d, 4.0, est, "A", "p_no_minority") < v(d, 4.0, "E0_original", "A", "p_no_minority")))
    for e, w in ((1.0, "One"), (4.0, "Four")):
        mac(f"reallocBetterRmseEps{w}", cnt(lambda d: v(d, e, "E0_original", "f0.20", "rmse_count") < v(d, e, "E0_original", "A", "rmse_count")))
        mac(f"reallocBetterOmitEps{w}", cnt(lambda d: v(d, e, "E0_original", "f0.20", "p_no_minority") < v(d, e, "E0_original", "A", "p_no_minority")))
        mac(f"reallocPoolBetterOmitEps{w}", cnt(lambda d: v(d, e, "E4_scalar_ivw", "f0.20", "p_no_minority") < v(d, e, "E0_original", "f0.20", "p_no_minority")))
        mac(f"ckdOmitOrig{w}", f"{v('ckd', e, 'E0_original', 'A', 'p_no_minority'):.3f}")
        mac(f"ckdOmitPool{w}", f"{v('ckd', e, 'E3_ivw', 'A', 'p_no_minority'):.3f}")
        mac(f"ckdOmitRealloc{w}", f"{v('ckd', e, 'E0_original', 'f0.20', 'p_no_minority'):.3f}")
    mac("maxMajorityOmitEpsOne", f"{max(v(d, 1.0, 'E0_original', 'A', 'p_no_majority') for d in D):.3f}")
    drops = [1 - 0.8 * (len(CFG['datasets'][d]['domains']) + 1) / len(CFG['datasets'][d]['domains']) for d in D]
    mac("featBudgetDropMin", f"{100 * min(drops):.0f}")
    mac("featBudgetDropMax", f"{100 * max(drops):.0f}")
    hdr = r"O & P & SP & O$_{.2}$ & SP$_{.2}$"
    lines = [r"\begin{tabular}{llrrrrrrrrrr}", r"\toprule",
             r"Dataset & $\varepsilon$ & \multicolumn{5}{c}{RMSE of class count} & \multicolumn{5}{c}{Minority omission} \\",
             r"\cmidrule(lr){3-7}\cmidrule(lr){8-12}", f"& & {hdr} & {hdr} \\\\", r"\midrule"]
    for d in D:
        for e in (1.0, 4.0):
            rm = " & ".join(f"{v(d, e, est, al, 'rmse_count'):.1f}" for est, al in arms)
            om = " & ".join(f"{v(d, e, est, al, 'p_no_minority'):.2f}" for est, al in arms)
            lines.append(f"{NAMES.get(d, d) if e == 1.0 else ''} & {e:g} & {rm} & {om} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_phase1_class.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[4] class summary (smallest fraction, s=0.5):",
          {k: MAC[k] for k in MAC if k.startswith(("pool", "realloc", "ckdOmit", "maxMajority", "featBudget"))})


def part5(v3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    st = v3[(v3.kind == "stress") & (v3.s == 0.0) & (v3.estimator != "C_oracle_nonprivate") & v3.alloc.isin(["A", "f0.20", "B"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, eps in zip(axes, (1.0, 4.0)):
        g = st[st.eps == eps]
        k = ["dataset", "alloc", "estimator"]
        j = pd.concat([g[g.n1 == 0].set_index(k).p_no_label1.rename("a0"),
                       g[g.n1 == 1].set_index(k).p_no_label1.rename("a1")], axis=1).dropna()
        for alloc, mk in (("A", "o"), ("f0.20", "s"), ("B", "^")):
            jj = j.xs(alloc, level="alloc")
            ax.scatter(1 - jj.a0, jj.a1, marker=mk, s=14, alpha=0.6, label=f"allocation {alloc}")
        x = np.linspace(0, 1, 401)
        ax.plot(x, np.maximum.reduce([math.exp(-eps) * (1 - x), 1 - math.exp(eps) * x, np.zeros_like(x)]),
                "k--", lw=1, label="lower limit for any eps-DP synthesizer")
        ax.set_xlabel("false presence: P(label 1 present | 0 records)")
        ax.set_ylabel("omission: P(label 1 absent | 1 record)")
        ax.set_title(f"epsilon = {eps:g}, no smoothing")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "phase1_presence_tradeoff.png", dpi=200)
    plt.close(fig)
    print("[5] figures/phase1_presence_tradeoff.png redrawn with the two-sided limit")


def main():
    v3 = pd.read_csv(RES / "consistency_sim3.csv")
    part1()
    part2(v3)
    part3()
    part4(v3)
    part5(v3)
    (TAB / "values_phase1.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(MAC.items())) + "\n",
                                           encoding="utf-8")
    print(f"wrote tables/values_phase1.tex ({len(MAC)} macros), table_presence_bound.tex, table_collapse_exact.tex, "
          f"table_phase1_class.tex")


if __name__ == "__main__":
    main()

