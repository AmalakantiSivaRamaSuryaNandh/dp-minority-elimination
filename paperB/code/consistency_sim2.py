#!/usr/bin/env python
"""Paper B, phase 1 v2: class-count estimators with a FIXED label, real CKD domains,
zero and small counts, prior sensitivity and false class presence.

Changes from v1 (RESEARCH_AUDIT.md I-11, I-12):
 * every estimator estimates the count of label 1; the true minority identity is
   used only to compute evaluation metrics;
 * label-1 counts include 0, 1, 2, 3 (class absent or nearly absent);
 * no single success criterion: bias, RMSE, proportion error, probability that the
   synthetic sample has no label-1 record (false presence when n1 = 0, class loss
   otherwise) and single-class probability;
 * posterior means under three beta-binomial(a, a) priors, plus the MAP estimate
   (marginal MLE under the uniform prior), which can return exactly zero;
 * smoothing s = 0.5 (synthesizer default) and s = 0 (separates smoothing effects);
 * weighted median uses the midpoint of the lower and upper medians;
 * CKD feature domains from paper4/colab/data/bins.json.
Measurement model and privacy argument as in consistency_sim.py (replace-one, n public;
all estimators are post-processing; E2/E4 use a sensitivity-one class release with the
same class budget). C_oracle_nonprivate uses true counts and is NOT private.
"""
import argparse
import math
import sys
import time

import numpy as np

from consistency_sim import lap_logpdf, lap_sum_logpdf

CKD_DOMAINS = [13, 11, 13, 11, 11, 21, 10, 11, 11, 11, 11, 7, 8, 8, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4]
SETTINGS = {"CKD n=24": (24, [0, 1, 2, 3, 5, 9, 12], CKD_DOMAINS),
            "CKD n=240": (240, [0, 1, 3, 9, 30, 90], CKD_DOMAINS)}
ALLOCS = {"A": None, "f0.20": 0.20, "B": 0.50}
EPS = [0.5, 1.0, 2.0, 4.0, 8.0]
PRIORS = {"unif": 1.0, "jeff": 0.5, "a5": 5.0}
SMOOTH = [0.5, 0.0]
COUNT_EST = ["E1_reconciled", "E2_scalar", "E3_ivw", "E4_scalar_ivw", "E6_l1_median", "E5_map"] + \
            [f"E5_mean_{p}" for p in PRIORS]


def scales(frac, eps, F):
    f = 1.0 / (F + 1) if frac is None else frac
    return 2.0 / (f * eps), 2.0 / ((1.0 - f) * eps / F), f


def simulate(n1, n0, d, b_c, b_f, R, rng):
    d = np.asarray(d, dtype=float)

    def g():
        return rng.gamma(shape=d[None, :], scale=b_f, size=(R, len(d)))
    return {"y1": n1 + rng.laplace(0.0, b_c, R), "y0": n0 + rng.laplace(0.0, b_c, R),
            "sc1": n1 + rng.laplace(0.0, b_c / 2.0, R), "S1": n1 + g() - g(), "S0": n0 + g() - g()}


def wmedian_mid(pts, w):
    idx = np.argsort(pts, axis=1)
    sp = np.take_along_axis(pts, idx, axis=1)
    cw = np.cumsum(w[idx], axis=1)
    half = 0.5 * cw[:, -1:]
    lo = (cw >= half * (1 - 1e-12)).argmax(axis=1)
    hi = (cw > half * (1 + 1e-12)).argmax(axis=1)
    r = np.arange(len(pts))
    return 0.5 * (sp[r, lo] + sp[r, hi])


def log_prior(n, a):
    lp = np.array([math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                   + math.lgamma(k + a) + math.lgamma(n - k + a) for k in range(n + 1)])
    return lp - lp.max()


def posterior_family(y1, y0, S1, S0, n, d, b_c, b_f, chunk=200):
    R = len(y1)
    k = np.arange(n + 1, dtype=float)
    lpri = {name: log_prior(n, a) for name, a in PRIORS.items()}
    out = {f"E5_mean_{p}": np.empty(R) for p in PRIORS}
    out["E5_map"] = np.empty(R)
    for a0 in range(0, R, chunk):
        sl = slice(a0, min(a0 + chunk, R))
        ll = lap_logpdf(y1[sl, None] - k, b_c) + lap_logpdf(y0[sl, None] - (n - k), b_c)
        for j, dj in enumerate(d):
            ll = ll + lap_sum_logpdf(S1[sl, j, None] - k, dj, b_f)
            ll = ll + lap_sum_logpdf(S0[sl, j, None] - (n - k), dj, b_f)
        out["E5_map"][sl] = k[np.argmax(ll, axis=1)]
        for name in PRIORS:
            t = ll + lpri[name]
            t -= t.max(axis=1, keepdims=True)
            w = np.exp(t)
            out[f"E5_mean_{name}"][sl] = (w @ k) / w.sum(axis=1)
    return out


def counts(ms, n, d, b_c, b_f, mle_draws):
    d = np.asarray(d, dtype=float)
    y1, y0, sc1, S1, S0 = ms["y1"], ms["y0"], ms["sc1"], ms["S1"], ms["S0"]
    raw = {}
    rec = (y1 - y0 + n) / 2.0
    raw["E1_reconciled"] = rec
    raw["E2_scalar"] = sc1
    fe = (S1 - S0 + n) / 2.0
    wf = 1.0 / (d * b_f ** 2)
    raw["E3_ivw"] = (rec / b_c ** 2 + fe @ wf) / (1.0 / b_c ** 2 + wf.sum())
    wc = 2.0 / b_c ** 2
    raw["E4_scalar_ivw"] = (sc1 * wc + fe @ wf) / (wc + wf.sum())
    pts = np.column_stack([y1, n - y0, S1, n - S0])
    w = np.concatenate([[1.0 / b_c, 1.0 / b_c], np.full(2 * len(d), 1.0 / b_f)])
    raw["E6_l1_median"] = wmedian_mid(pts, w)
    out = {k: (np.clip(v, 0, n), v <= 0) for k, v in raw.items()}
    if mle_draws:
        K = min(mle_draws, len(y1))
        for k, v in posterior_family(y1[:K], y0[:K], S1[:K], S0[:K], n, d, b_c, b_f).items():
            out[k] = (v, (v <= 0) if k == "E5_map" else None)
    return out


def p_original(y1, y0, s):
    z1, z0 = np.maximum(y1, 0.0), np.maximum(y0, 0.0)
    if s > 0:
        return (z1 + s) / (z1 + z0 + 2.0 * s)
    tot = z1 + z0
    return np.where(tot > 0, z1 / np.where(tot > 0, tot, 1.0), 0.5)


def metrics(p, n1, n, clip):
    imp = n * p
    with np.errstate(divide="ignore"):
        lp, lq = np.log(p), np.log1p(-p)
    no1, no0 = np.exp(n * lq), np.exp(n * lp)
    return {"bias_count": float(imp.mean() - n1), "rmse_count": float(np.sqrt(np.mean((imp - n1) ** 2))),
            "mae_prop": float(np.mean(np.abs(p - n1 / n))),
            "clip_rate": float(np.mean(clip)) if clip is not None else float("nan"),
            "p_no_label1": float(no1.mean()), "p_single_class": float(np.mean(no1 + no0))}


def run_tests():
    rng = np.random.default_rng(11)
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")
        ok = ok and bool(cond)

    d, n, b_c, b_f = [3, 5, 4], 30, 6.0, 9.0
    ms = simulate(7, 23, d, b_c, b_f, 500, rng)
    sw = {"y1": ms["y0"], "y0": ms["y1"], "sc1": ms["sc1"], "S1": ms["S0"], "S0": ms["S1"]}
    a, b = counts(ms, n, d, b_c, b_f, 500), counts(sw, n, d, b_c, b_f, 500)
    for k in ("E1_reconciled", "E3_ivw", "E6_l1_median", "E5_mean_unif", "E5_mean_jeff", "E5_mean_a5"):
        dev = float(np.max(np.abs(a[k][0] + b[k][0] - n)))
        check(f"T6 label symmetry {k}", dev < 1e-6, f"max |n1_hat + n0_hat(swapped) - n| = {dev:.2e}")
    ms = simulate(0, 24, [4] * 5, 0.01, 0.01, 200, rng)
    est = counts(ms, 24, [4] * 5, 0.01, 0.01, 200)
    check("T7 MAP is zero for an absent class (tiny noise)", float(est["E5_map"][0].max()) == 0.0,
          f"max MAP = {est['E5_map'][0].max():.3f}")
    check("T7 posterior mean near zero for an absent class (tiny noise)", float(est["E5_mean_unif"][0].max()) < 0.01,
          f"max mean = {est['E5_mean_unif'][0].max():.4f}")
    pna = metrics(est["E3_ivw"][0] / 24, 0, 24, None)["p_no_label1"]
    check("T7 without smoothing an absent class stays absent", pna > 0.99, f"P(no label-1 record) = {pna:.4f}")
    F = len(CKD_DOMAINS)
    bb = 2.0 * (F + 1)
    inv = sum(1.0 / x for x in CKD_DOMAINS)
    est = counts(simulate(5000, 5000, CKD_DOMAINS, bb, bb, 100000, rng), 10000, CKD_DOMAINS, bb, bb, 0)
    for k, th in (("E1_reconciled", bb), ("E3_ivw", bb / math.sqrt(1 + inv)), ("E4_scalar_ivw", bb / math.sqrt(2 + inv))):
        sd = float(np.std(est[k][0]))
        check(f"T8 CKD eps=1 allocation A sd {k}", abs(sd / th - 1) < 0.02, f"sim={sd:.2f}, analytic={th:.2f}")
    for nn in (24, 240):
        check(f"T9 a=1 prior is uniform (n={nn})", float(np.ptp(log_prior(nn, 1.0))) < 1e-9, "flat")
    print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
    return ok


def summary(df):
    import pandas as pd
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    cols = ["E0_original"] + COUNT_EST + ["C_oracle_nonprivate"]

    def show(title, sub, metric):
        t = sub.pivot_table(index="n1", columns="estimator", values=metric)
        print(f"\n== {title}: {metric} ==")
        print(t[[c for c in cols if c in t.columns]].round(3).to_string())

    for setting in df.setting.unique():
        for eps in (1.0, 4.0):
            sub = df[(df.setting == setting) & (df.alloc == "A") & (df.eps == eps) & (df.s == 0.5)]
            for metric in ("bias_count", "rmse_count", "p_no_label1"):
                show(f"{setting}, A, eps={eps:g}, s=0.5", sub, metric)
        sub = df[(df.setting == setting) & (df.alloc == "A") & (df.eps == 4.0) & (df.s == 0.0)]
        show(f"{setting}, A, eps=4, s=0 (no smoothing)", sub, "p_no_label1")
    sub = df[(df.setting == "CKD n=24") & (df.s == 0.5) & df.eps.isin([1.0, 4.0])
             & df.estimator.isin(["E0_original", "E3_ivw", "E5_mean_unif"])]
    print("\n== CKD n=24, s=0.5: rmse_count by allocation ==")
    print(sub.pivot_table(index=["eps", "n1"], columns=["estimator", "alloc"], values="rmse_count").round(2).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--mle-draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261208)
    ap.add_argument("--out", default="results/consistency_sim2.csv")
    args = ap.parse_args()
    if args.test:
        sys.exit(0 if run_tests() else 1)
    import pandas as pd
    F = len(CKD_DOMAINS)
    bb, inv = 2.0 * (F + 1), sum(1.0 / x for x in CKD_DOMAINS)
    print(f"CKD analytic class-count sd, eps=1, allocation A: single cell {math.sqrt(2) * bb:.2f}; reconciled {bb:.2f}; "
          f"pooled {bb / math.sqrt(1 + inv):.2f}; scalar+pooled {bb / math.sqrt(2 + inv):.2f}")
    t0, rows = time.time(), []
    for si, (name, (n, n1s, d)) in enumerate(SETTINGS.items()):
        for ii, n1 in enumerate(n1s):
            for ai, (alloc, frac) in enumerate(ALLOCS.items()):
                for ei, eps in enumerate(EPS):
                    b_c, b_f, f = scales(frac, eps, len(d))
                    rng = np.random.default_rng([args.seed, si, ii, ai, ei])
                    ms = simulate(n1, n - n1, d, b_c, b_f, args.draws, rng)
                    est = counts(ms, n, d, b_c, b_f, args.mle_draws)
                    base = dict(setting=name, n=n, n1=n1, alloc=alloc, class_frac=round(f, 4), eps=eps,
                                b_c=round(b_c, 3), b_f=round(b_f, 3))
                    for s in SMOOTH:
                        rows.append({**base, "s": s, "estimator": "E0_original", "draws": args.draws,
                                     **metrics(p_original(ms["y1"], ms["y0"], s), n1, n, ms["y1"] <= 0)})
                        for k, (nh, clip) in est.items():
                            rows.append({**base, "s": s, "estimator": k, "draws": len(nh),
                                         **metrics((nh + s) / (n + 2 * s), n1, n, clip)})
                        rows.append({**base, "s": s, "estimator": "C_oracle_nonprivate", "draws": 1,
                                     **metrics(np.array([(n1 + s) / (n + 2 * s)]), n1, n, None)})
            print(f"done {name} n1={n1} ({time.time() - t0:.0f} s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    summary(df)
    print(f"\nwrote {args.out} ({len(df)} rows, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
