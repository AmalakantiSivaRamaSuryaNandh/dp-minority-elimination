#!/usr/bin/env python
"""Paper B, phase 1 v3: class-count estimators on the real configuration of all six datasets.

Inputs: configs/phase1_config.json (extract_phase1_config.py): real feature-domain sizes and
exact training counts (label 1 = positive class) at every eligible fraction.
Estimators, measurement model and privacy argument: consistency_sim2.py (unchanged).
Additions (RESEARCH_AUDIT.md, update 2026-12-08):
 * MAE of the implied count; absence of each label; absence of the minority label;
 * s = 0 fallback for E0 (both class cells <= 0 -> p = 0.5) with its frequency (D-11);
 * label-swap symmetry tests for every estimator (scalar release swapped as n - sc1);
 * empirical check of the eps-DP absence inequality (T-01)
     P(no label-1 | n1 = k) >= exp(-k eps) P(no label-1 | n1 = 0), and the reverse;
 * stress cells n1 = 0..3 at each dataset's smallest eligible fraction;
 * posterior estimators only for n <= 250 (runtime; negative control, D-12);
 * plots and a provenance file (versions, git commit, config and script hashes, seeds).
The true minority label is used only for evaluation.
"""
import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from consistency_sim2 import counts, p_original, simulate

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "configs" / "phase1_config.json"
ALLOCS = {"A": None, "f0.10": 0.10, "f0.20": 0.20, "B": 0.50}
EPS = [0.5, 1.0, 2.0, 4.0, 8.0]
SMOOTH = [0.5, 0.0]
STRESS_N1 = [0, 1, 2, 3]
POST_MAX_N = 250
EST = ["E0_original", "E1_reconciled", "E2_scalar", "E3_ivw", "E4_scalar_ivw", "E6_l1_median", "E5_map", "E5_mean_unif"]
CKD_EXPECTED = [13, 11, 13, 11, 11, 21, 10, 11, 11, 11, 11, 7, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]


def scales(frac, eps, F):
    f = 1.0 / (F + 1) if frac is None else frac
    return 2.0 / (f * eps), 2.0 / ((1.0 - f) * eps / F), f


def metrics3(p, n1, n, clip=None, fallback=None):
    imp = n * p
    with np.errstate(divide="ignore"):
        lp, lq = np.log(p), np.log1p(-p)
    no1, no0 = np.exp(n * lq), np.exp(n * lp)
    err = imp - n1
    R = len(p)
    return {"bias_count": float(err.mean()), "mae_count": float(np.abs(err).mean()),
            "rmse_count": float(np.sqrt(np.mean(err ** 2))), "mae_prop": float(np.mean(np.abs(p - n1 / n))),
            "clip_rate": float(np.mean(clip)) if clip is not None else float("nan"),
            "fallback_rate": float(np.mean(fallback)) if fallback is not None else 0.0,
            "p_no_label1": float(no1.mean()), "se_no_label1": float(no1.std() / math.sqrt(R)) if R > 1 else 0.0,
            "p_no_label0": float(no0.mean()), "p_single_class": float(np.mean(no1 + no0)), "draws": R}


def run_cell(n, n1, d, frac, eps, draws, post_draws, seed):
    b_c, b_f, f = scales(frac, eps, len(d))
    ms = simulate(n1, n - n1, d, b_c, b_f, draws, np.random.default_rng(seed))
    est = counts(ms, n, d, b_c, b_f, post_draws if n <= POST_MAX_N else 0)
    out = []
    for s in SMOOTH:
        fb = ((ms["y1"] <= 0) & (ms["y0"] <= 0)) if s == 0 else None
        out.append(("E0_original", s, metrics3(p_original(ms["y1"], ms["y0"], s), n1, n, ms["y1"] <= 0, fb)))
        for k, (nh, clip) in est.items():
            out.append((k, s, metrics3((nh + s) / (n + 2 * s), n1, n, clip)))
        out.append(("C_oracle_nonprivate", s, metrics3(np.array([(n1 + s) / (n + 2 * s)]), n1, n)))
    return out, {"class_frac": round(f, 4), "b_c": round(b_c, 4), "b_f": round(b_f, 4)}


def run_tests(cfg):
    rng = np.random.default_rng(13)
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")
        ok = ok and bool(cond)

    d, n, b_c, b_f = [3, 5, 4, 7], 30, 6.0, 9.0
    ms = simulate(7, 23, d, b_c, b_f, 400, rng)
    sw = {"y1": ms["y0"], "y0": ms["y1"], "sc1": n - ms["sc1"], "S1": ms["S0"], "S0": ms["S1"]}
    a, b = counts(ms, n, d, b_c, b_f, 400), counts(sw, n, d, b_c, b_f, 400)
    for k in ("E1_reconciled", "E2_scalar", "E3_ivw", "E4_scalar_ivw", "E6_l1_median",
              "E5_mean_unif", "E5_mean_jeff", "E5_mean_a5"):
        dev = float(np.max(np.abs(a[k][0] + b[k][0] - n)))
        check(f"T10 label symmetry {k}", dev < 1e-6, f"max |n1_hat + n0_hat(swapped) - n| = {dev:.2e}")
    eq = float(np.mean(a["E5_map"][0] + b["E5_map"][0] == n))
    check("T10 label symmetry E5_map", eq >= 0.999, f"fraction exactly symmetric = {eq:.4f}")
    for s in (0.5, 0.0):
        dev = float(np.max(np.abs(p_original(ms["y1"], ms["y0"], s) + p_original(ms["y0"], ms["y1"], s) - 1)))
        check(f"T10 label symmetry E0 (s={s:g})", dev < 1e-12, f"max |p1 + p1(swapped) - 1| = {dev:.2e}")
    nn, bb, R = 24, 12.5, 400000
    ms = simulate(0, nn, [4], bb, bb, R, rng)
    fb = float(np.mean((ms["y1"] <= 0) & (ms["y0"] <= 0)))
    th = 0.25 * math.exp(-nn / bb)
    check("T11 s=0 fallback frequency (n1=0)", abs(fb - th) < 4 * math.sqrt(th * (1 - th) / R) + 1e-4,
          f"sim={fb:.4f}, formula={th:.4f}")
    dk = cfg["datasets"]["ckd"]["domains"]
    for eps in (1.0, 4.0):
        res = {}
        for n1 in (0, 1):
            out, _ = run_cell(24, n1, dk, None, eps, 100000, 2000, [99, n1, int(eps)])
            res[n1] = {(e, s): m for e, s, m in out}
        for e in ("E0_original", "E3_ivw", "E4_scalar_ivw", "E5_map", "E6_l1_median"):
            for s in (0.5, 0.0):
                m0, m1 = res[0][(e, s)], res[1][(e, s)]
                tol = 3 * math.sqrt(m0["se_no_label1"] ** 2 + m1["se_no_label1"] ** 2)
                c1 = m1["p_no_label1"] >= math.exp(-eps) * m0["p_no_label1"] - tol
                c2 = m0["p_no_label1"] >= math.exp(-eps) * m1["p_no_label1"] - tol
                check(f"T12 DP absence inequality eps={eps:g} {e} s={s:g}", c1 and c2,
                      f"P(abs|0)={m0['p_no_label1']:.4f}, P(abs|1)={m1['p_no_label1']:.4f}")
    c = cfg["datasets"]
    check("T13 CKD domains match the bins.json rule", c["ckd"]["domains"] == CKD_EXPECTED, str(c["ckd"]["domains"]))
    for name, dc in c.items():
        good = len(dc["domains"]) == len(dc["features"]) and all(0 < v["n_pos"] < v["n"] for v in dc["fractions"].values())
        check(f"T13 config {name}", good, f"F={len(dc['domains'])}, fractions={sorted(dc['fractions'], key=float)}")
    print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
    return ok


def provenance(args, out, t0):
    import matplotlib
    import pandas
    import scipy
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    except Exception:
        commit = "unavailable"
    script = Path(__file__).resolve()
    prov = {"script": "code/consistency_sim3.py", "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
            "git_head_at_run": commit, "config": "configs/phase1_config.json",
            "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(), "args": vars(args),
            "allocations": ALLOCS, "epsilons": EPS, "smoothing": SMOOTH, "stress_n1": STRESS_N1,
            "posterior_max_n": POST_MAX_N, "seed_rule": "default_rng([seed, dataset, fraction, alloc, eps, n1, stress])",
            "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pandas.__version__, "matplotlib": matplotlib.__version__, "platform": platform.platform(),
            "runtime_s": round(time.time() - t0, 1), "output": str(out.relative_to(ROOT))}
    (ROOT / "results" / "consistency_sim3_provenance.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")


def summary(df):
    import pandas as pd
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 60)
    tr = df[df.kind == "true"]
    t = tr[tr.fraction == tr.groupby("dataset").fraction.transform("min")]
    for metric in ("rmse_count", "mae_prop", "p_no_minority"):
        sub = t[(t.alloc == "A") & (t.s == 0.5) & t.eps.isin([1.0, 4.0])]
        tab = sub.pivot_table(index=["dataset", "eps"], columns="estimator", values=metric)
        print(f"\n== smallest eligible fraction, true counts, allocation A, s=0.5: {metric} ==")
        print(tab[[c for c in EST + ["C_oracle_nonprivate"] if c in tab.columns]].round(3).to_string())
    sub = t[(t.s == 0.5) & t.eps.isin([1.0, 4.0]) & t.estimator.isin(["E0_original", "E3_ivw", "E4_scalar_ivw"])]
    for metric in ("rmse_count", "p_no_minority"):
        print(f"\n== smallest eligible fraction, s=0.5: {metric} by allocation ==")
        print(sub.pivot_table(index=["dataset", "eps"], columns=["estimator", "alloc"], values=metric).round(3).to_string())
    st = df[(df.kind == "stress") & (df.alloc == "A") & df.eps.isin([1.0, 4.0])
            & df.estimator.isin(["E0_original", "E3_ivw", "E4_scalar_ivw", "E5_map", "E5_mean_unif"])]
    print("\n== stress cells, allocation A: P(no label-1 record) [n1=0 correct absence; n1>0 class loss] ==")
    print(st.pivot_table(index=["dataset", "eps", "s"], columns=["estimator", "n1"], values="p_no_label1").round(3).to_string())
    fb = df[(df.estimator == "E0_original") & (df.s == 0.0)]
    print(f"\nE0 s=0 fallback (both class cells <= 0): mean {fb.fallback_rate.mean():.4f}, max {fb.fallback_rate.max():.4f}")
    key = ["dataset", "alloc", "eps", "s", "estimator"]
    sd = df[(df.kind == "stress") & (df.estimator != "C_oracle_nonprivate")]
    base = sd[sd.n1 == 0].set_index(key)[["p_no_label1", "se_no_label1"]]
    tot, viol = 0, []
    for k in (1, 2, 3):
        cur = sd[sd.n1 == k].set_index(key)[["p_no_label1", "se_no_label1"]]
        j = cur.join(base.add_suffix("_0"), how="inner")
        for idx, r in j.iterrows():
            tot += 1
            lim = math.exp(-k * idx[2])
            tol = 3 * math.sqrt(r.se_no_label1 ** 2 + r.se_no_label1_0 ** 2)
            if r.p_no_label1 < lim * r.p_no_label1_0 - tol or r.p_no_label1_0 < lim * r.p_no_label1 - tol:
                viol.append((idx, k))
    print(f"DP absence inequality (T-01): {len(viol)} violations in {tot} checks" + (f"; first: {viol[:5]}" if viol else ""))
    sub = t[(t.alloc == "A") & (t.s == 0.5) & t.eps.isin([1.0, 4.0]) & t.estimator.isin(EST)].copy()
    sub["rel_rmse"] = sub.rmse_count / sub.n
    print("\n== EXPLORATORY: relative RMSE (RMSE / n), mean over datasets and eps 1, 4; allocation A, smallest fraction ==")
    print(sub.groupby("estimator").rel_rmse.mean().reindex(EST).round(4).to_string())


def plots(df):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    figdir = ROOT / "figures"
    figdir.mkdir(exist_ok=True)
    tr = df[(df.kind == "true") & (df.s == 0.5)]
    t = tr[tr.fraction == tr.groupby("dataset").fraction.transform("min")]
    names = list(dict.fromkeys(t.dataset))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True)
    lines = [("E0_original", "A", "original, equal split"), ("E3_ivw", "A", "pooled, equal split"),
             ("E4_scalar_ivw", "A", "scalar + pooled, equal split"), ("E5_map", "A", "MAP, equal split"),
             ("E0_original", "f0.20", "original, class share 0.20"),
             ("E4_scalar_ivw", "f0.20", "scalar + pooled, class share 0.20")]
    for ax, name in zip(axes.ravel(), names):
        g = t[t.dataset == name]
        for e, a, lab in lines:
            h = g[(g.estimator == e) & (g.alloc == a)].sort_values("eps")
            if len(h):
                ax.plot(h.eps, h.rmse_count, marker="o", ms=3, label=lab)
        ax.set_title(f"{name} (n={int(g.n.iloc[0])})")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("epsilon")
    for ax in axes[:, 0]:
        ax.set_ylabel("RMSE of implied class count")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(figdir / "phase1_rmse_vs_eps.png", dpi=200)
    plt.close(fig)
    st = df[(df.kind == "stress") & (df.s == 0.0) & (df.estimator != "C_oracle_nonprivate") & df.alloc.isin(["A", "f0.20", "B"])]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    for ax, eps in zip(axes, (1.0, 4.0)):
        g = st[st.eps == eps]
        k = ["dataset", "alloc", "estimator"]
        j = pd.concat([g[g.n1 == 0].set_index(k).p_no_label1.rename("a0"),
                       g[g.n1 == 1].set_index(k).p_no_label1.rename("a1")], axis=1).dropna()
        for alloc, mk in (("A", "o"), ("f0.20", "s"), ("B", "^")):
            jj = j.xs(alloc, level="alloc")
            ax.scatter(1 - jj.a0, jj.a1, marker=mk, s=14, alpha=0.6, label=f"allocation {alloc}")
        x = np.linspace(0, 1, 101)
        ax.plot(x, math.exp(-eps) * (1 - x), "k--", lw=1, label="eps-DP limit")
        ax.set_xlabel("false presence: P(label present | n1 = 0)")
        ax.set_ylabel("class loss: P(label absent | n1 = 1)")
        ax.set_title(f"epsilon = {eps:g}, no smoothing")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figdir / "phase1_presence_tradeoff.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--post-draws", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out", default="results/consistency_sim3.csv")
    args = ap.parse_args()
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if args.test:
        sys.exit(0 if run_tests(cfg) else 1)
    import pandas as pd
    t0, rows = time.time(), []
    for di, (name, dc) in enumerate(cfg["datasets"].items()):
        d = dc["domains"]
        frs = sorted(dc["fractions"], key=float)
        for fi, fr in enumerate(frs):
            n, npos = dc["fractions"][fr]["n"], dc["fractions"][fr]["n_pos"]
            minority = 1 if npos < n - npos else 0
            cells = [("true", npos)] + ([("stress", k) for k in STRESS_N1] if fi == 0 else [])
            for kind, n1 in cells:
                for ai, (alloc, frac) in enumerate(ALLOCS.items()):
                    for ei, eps in enumerate(EPS):
                        seed = [args.seed, di, fi, ai, ei, n1, int(kind == "stress")]
                        out, info = run_cell(n, n1, d, frac, eps, args.draws, args.post_draws, seed)
                        lab = minority if kind == "true" else 1
                        for est, s, m in out:
                            rows.append({"dataset": name, "fraction": float(fr), "kind": kind, "n": n, "n1": n1,
                                         "minority_label": lab, "alloc": alloc, "eps": eps, "s": s, "estimator": est,
                                         "seed": "-".join(map(str, seed)), **info, **m,
                                         "p_no_minority": m["p_no_label1"] if lab == 1 else m["p_no_label0"]})
            print(f"done {name} fraction {fr} (n={n}, n_pos={npos})  {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / args.out
    df.to_csv(out, index=False)
    provenance(args, out, t0)
    summary(df)
    plots(df)
    print(f"\nwrote {args.out} ({len(df)} rows), figures/phase1_*.png, results/consistency_sim3_provenance.json")


if __name__ == "__main__":
    main()

