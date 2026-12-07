#!/usr/bin/env python
"""Paper B, phase 1: can minority-class loss be prevented at the same privacy cost?

Class-count step of the class-conditional Laplace histogram synthesizer only.
Feature fidelity and downstream utility need the real pipeline (phase 2).

Measurement model (manuscript Sec. 3.1; replace-one adjacency, n public):
  class histogram    y_c  = n_c + Lap(b_c)                 c in {min, maj}
  feature j (joint)  S_jc = n_c + sum of d_j iid Lap(b_f)  (row sum of class row c)
  b = 2 / eps_vector (L1 sensitivity 2 per histogram vector)
Estimators use only the noisy measurements, n, d_j and the noise scales, so they
are post-processing of the same eps-DP release. E2 and E4 replace the class
histogram by a sensitivity-one count with the same class budget (different
mechanism, same eps). C_oracle uses the true counts (not private).
Scenario counts are approximate (Table 1 percentages); every feature has --d
cells per class row until the real domain sizes are read (phase 2).
Run with --test first.
"""
import argparse
import math
import sys
import time

import numpy as np

SCENARIOS = {  # name: (minority m, majority M, features F)
    "CKD 10%": (9, 15, 24),
    "Heart disease 10%": (8, 10, 13),
    "Heart failure 10%": (6, 12, 11),
    "Liver 10%": (10, 24, 10),
    "Hepatitis 25%": (5, 18, 19),
    "Cervical 10%": (3, 47, 32),
}
ALLOCS = ["A", "f0.10", "f0.20", "B"]
EPS = [0.5, 1.0, 2.0, 4.0, 8.0]
ORDER = ["E0_original", "E1_reconciled", "E2_scalar", "E3_ivw", "E4_scalar_ivw",
         "E5_posterior", "E6_l1_median", "C_oracle"]


def lap_logpdf(z, b):
    return -np.abs(z) / b - math.log(2.0 * b)


def lap_sum_logpdf(z, d, b):
    """Exact log density of the sum of d iid Laplace(0, b) variables."""
    z = np.asarray(z, dtype=float)
    a = np.abs(z.ravel()) / b
    d = int(d)
    pw = np.arange(d - 1, -1, -1, dtype=float)  # d-1-k for k = 0..d-1
    logc = np.array([math.lgamma(d + k) - math.lgamma(k + 1) - math.lgamma(d - k)
                     - k * math.log(2.0) for k in range(d)])
    with np.errstate(divide="ignore", invalid="ignore"):
        la = np.log(a)[:, None]
        terms = logc[None, :] + np.where(pw[None, :] == 0.0, 0.0, pw[None, :] * la)
    mx = terms.max(axis=1, keepdims=True)
    lse = (mx + np.log(np.exp(terms - mx).sum(axis=1, keepdims=True))).ravel()
    out = lse - a - math.log(b) - d * math.log(2.0) - math.lgamma(d)
    return out.reshape(z.shape)


def scales(alloc, eps, F):
    f = 1.0 / (F + 1) if alloc == "A" else 0.5 if alloc == "B" else float(alloc[1:])
    eps_c, eps_f = f * eps, (1.0 - f) * eps / F
    return 2.0 / eps_c, 2.0 / eps_f, f


def simulate(m, M, d, b_c, b_f, R, rng):
    d = np.asarray(d, dtype=float)
    meas = {"y_min": m + rng.laplace(0.0, b_c, R),
            "y_maj": M + rng.laplace(0.0, b_c, R),
            # sensitivity-one release, same eps_c => scale b_c/2. Releasing the count
            # of a fixed label gives the same law for the reconstructed minority count.
            "scalar_min": m + rng.laplace(0.0, b_c / 2.0, R)}
    if len(d):
        def g():  # sum of d_j Laplace(b_f) = Gamma(d_j, b_f) - Gamma(d_j, b_f)
            return rng.gamma(shape=d[None, :], scale=b_f, size=(R, len(d)))
        meas["S_min"] = m + g() - g()
        meas["S_maj"] = M + g() - g()
    return meas


def wmedian(pts, w):
    idx = np.argsort(pts, axis=1)
    sp = np.take_along_axis(pts, idx, axis=1)
    cw = np.cumsum(w[idx], axis=1)
    j = (cw >= 0.5 * cw[:, -1:]).argmax(axis=1)
    return sp[np.arange(len(pts)), j]


def posterior_mean(meas, n, d, b_c, b_f, chunk=400):
    """Posterior mean of the minority count on {0..n}, uniform prior, exact
    Laplace / sum-of-Laplace likelihoods of the class cells and row sums."""
    R = len(meas["y_min"])
    k = np.arange(n + 1, dtype=float)
    out = np.empty(R)
    for a in range(0, R, chunk):
        sl = slice(a, min(a + chunk, R))
        ll = (lap_logpdf(meas["y_min"][sl, None] - k, b_c)
              + lap_logpdf(meas["y_maj"][sl, None] - (n - k), b_c))
        for j, dj in enumerate(d):
            ll = ll + lap_sum_logpdf(meas["S_min"][sl, j, None] - k, dj, b_f)
            ll = ll + lap_sum_logpdf(meas["S_maj"][sl, j, None] - (n - k), dj, b_f)
        ll -= ll.max(axis=1, keepdims=True)
        w = np.exp(ll)
        w /= w.sum(axis=1, keepdims=True)
        out[sl] = w @ k
    return out


def p_from_count(nh, n, s):
    return (nh + s) / (n + 2.0 * s)


def estimates(meas, n, d, b_c, b_f, s, mle_draws=0):
    out = {}
    zm, zM = np.maximum(meas["y_min"], 0.0), np.maximum(meas["y_maj"], 0.0)
    out["E0_original"] = (zm, (zm + s) / (zm + zM + 2.0 * s))
    rec = (meas["y_min"] - meas["y_maj"] + n) / 2.0
    nh = np.clip(rec, 0, n)
    out["E1_reconciled"] = (nh, p_from_count(nh, n, s))
    nh = np.clip(meas["scalar_min"], 0, n)
    out["E2_scalar"] = (nh, p_from_count(nh, n, s))
    if "S_min" in meas:
        d = np.asarray(d, dtype=float)
        fe = (meas["S_min"] - meas["S_maj"] + n) / 2.0
        wf = 1.0 / (d * b_f ** 2)
        raw = (rec / b_c ** 2 + fe @ wf) / (1.0 / b_c ** 2 + wf.sum())
        nh = np.clip(raw, 0, n)
        out["E3_ivw"] = (nh, p_from_count(nh, n, s))
        wc = 2.0 / b_c ** 2
        raw = (meas["scalar_min"] * wc + fe @ wf) / (wc + wf.sum())
        nh = np.clip(raw, 0, n)
        out["E4_scalar_ivw"] = (nh, p_from_count(nh, n, s))
        pts = np.column_stack([meas["y_min"], n - meas["y_maj"], meas["S_min"], n - meas["S_maj"]])
        w = np.concatenate([[1.0 / b_c, 1.0 / b_c], np.full(2 * len(d), 1.0 / b_f)])
        nh = np.clip(wmedian(pts, w), 0, n)
        out["E6_l1_median"] = (nh, p_from_count(nh, n, s))
        if mle_draws:
            sub = {key: v[:mle_draws] for key, v in meas.items()}
            nh = posterior_mean(sub, n, d, b_c, b_f)
            out["E5_posterior"] = (nh, p_from_count(nh, n, s))
    return out


def metrics(nh, p, m, n):
    r = {"zero_rate": float(np.mean(nh < 0.5)), "clip_rate": float(np.mean(nh <= 0.0)),
         "mean_count": float(np.mean(nh)), "rmse_count": float(np.sqrt(np.mean((nh - m) ** 2))),
         "mae_p": float(np.mean(np.abs(p - m / n)))}
    lp, lq = np.log(p), np.log1p(-p)
    for mult in (1, 5, 20):
        N = mult * n
        r[f"pi_{mult}x"] = float(np.mean(np.exp(N * lp) + np.exp(N * lq)))
    return r


def pi_exact_E0(m, M, b, s, N, K=2001, width=40.0):
    """Single-class probability of the original mechanism by quadrature over the
    two clipped noisy counts (atom at zero + continuous part)."""
    def clipped(c):
        q = 0.5 * math.exp(-c / b)
        z = np.linspace(0.0, c + width * b, K)[1:]
        w = np.exp(-np.abs(z - c) / b)
        w *= (1.0 - q) / w.sum()
        return np.concatenate([[0.0], z]), np.concatenate([[q], w])
    zm, wm = clipped(m)
    zM, wM = clipped(M)
    p = (zm[:, None] + s) / (zm[:, None] + zM[None, :] + 2.0 * s)
    f = np.exp(N * np.log(p)) + np.exp(N * np.log1p(-p))
    return float(wm @ f @ wM)


def pi_heuristic(m, M, b, s, N):
    qm, qM = 0.5 * math.exp(-m / b), 0.5 * math.exp(-M / b)
    return qm * (1 - s / (M + 2 * s)) ** N + qM * (1 - s / (m + 2 * s)) ** N


def run_tests():
    rng = np.random.default_rng(7)
    ok = True

    def check(name, cond, detail):
        nonlocal ok
        print(f"{'PASS' if cond else 'FAIL'}  {name}: {detail}")
        ok = ok and bool(cond)

    for d in (1, 2, 5, 9):
        b = 3.0
        z = np.linspace(-120 * b, 120 * b, 200001)
        f = np.exp(lap_sum_logpdf(z, d, b))
        dz = z[1] - z[0]
        mass, var = f.sum() * dz, (z * z * f).sum() * dz
        check(f"T1 sum-of-Laplace density d={d}", abs(mass - 1) < 1e-4 and abs(var / (2 * d * b * b) - 1) < 1e-3,
              f"mass={mass:.6f}, var/(2db^2)={var / (2 * d * b * b):.5f}")
    x = np.array([0.0, 0.5, 2.0, 7.0])
    ref = (x ** 2 + 3 * x + 3) * np.exp(-x) / 16
    dev = np.max(np.abs(np.exp(lap_sum_logpdf(x, 3, 1.0)) / ref - 1))
    check("T1b d=3 closed form", dev < 1e-10, f"max rel dev={dev:.1e}")
    m, M, n, R = 9, 15, 24, 400000
    for b in (50.0, 12.5):
        x = m / b
        est = estimates(simulate(m, M, [], b, b, R, rng), n, [], b, b, 0.5)
        for name, th in (("E0_original", 0.5 * math.exp(-x)),
                         ("E1_reconciled", 0.5 * (1 + x) * math.exp(-2 * x)),
                         ("E2_scalar", 0.5 * math.exp(-2 * x))):
            obs = float(np.mean(est[name][0] <= 0))
            se = math.sqrt(th * (1 - th) / R)
            check(f"T2 clip {name} b={b:g}", abs(obs - th) < 4 * se + 1e-3, f"sim={obs:.4f}, formula={th:.4f}")
    d, b, R = [3, 4, 5, 6], 10.0, 200000
    est = estimates(simulate(500, 500, d, b, b, R, rng), 1000, d, b, b, 0.5)
    for name, prec0 in (("E3_ivw", 1 / b ** 2), ("E4_scalar_ivw", 2 / b ** 2)):
        vt = 1 / (prec0 + sum(1 / (dj * b * b) for dj in d))
        v = float(np.var(est[name][0]))
        check(f"T3 variance {name}", abs(v / vt - 1) < 0.03, f"sim={v:.3f}, formula={vt:.3f}")
    m, M, b, s, n = 9, 15, 50.0, 0.5, 24
    p = estimates(simulate(m, M, [], b, b, 400000, rng), n, [], b, b, s)["E0_original"][1]
    f = np.exp(n * np.log(p)) + np.exp(n * np.log1p(-p))
    mc, se, ex = float(f.mean()), float(f.std() / math.sqrt(len(f))), pi_exact_E0(m, M, b, s, n)
    check("T4 single-class quadrature vs MC", abs(mc - ex) < 4 * se + 2e-3, f"MC={mc:.4f}, quadrature={ex:.4f}")
    d = [4] * 5
    est = estimates(simulate(9, 15, d, 0.01, 0.01, 200, rng), 24, d, 0.01, 0.01, 0.5, mle_draws=200)
    for name in ("E3_ivw", "E4_scalar_ivw", "E5_posterior", "E6_l1_median"):
        dev = float(np.max(np.abs(est[name][0] - 9)))
        check(f"T5 near-noiseless {name}", dev < 0.5, f"max |n_hat - m| = {dev:.3f}")
    print("ALL TESTS PASSED" if ok else "SOME TESTS FAILED")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--mle-draws", type=int, default=4000)
    ap.add_argument("--d", type=int, default=4)
    ap.add_argument("--s", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--out", default="results/consistency_sim.csv")
    args = ap.parse_args()
    if args.test:
        sys.exit(0 if run_tests() else 1)
    import pandas as pd
    t0, rows, theory = time.time(), [], []
    for si, (name, (m, M, F)) in enumerate(SCENARIOS.items()):
        n, d = m + M, [args.d] * F
        for ai, alloc in enumerate(ALLOCS):
            for ei, eps in enumerate(EPS):
                b_c, b_f, f = scales(alloc, eps, F)
                rng = np.random.default_rng([args.seed, si, ai, ei])
                est = estimates(simulate(m, M, d, b_c, b_f, args.draws, rng), n, d, b_c, b_f, args.s, args.mle_draws)
                est["C_oracle"] = (np.array([float(m)]), np.array([p_from_count(m, n, args.s)]))
                sd_ivw = math.sqrt(1 / (1 / b_c ** 2 + sum(1 / (dj * b_f ** 2) for dj in d)))
                base = dict(scenario=name, alloc=alloc, class_frac=round(f, 4), eps=eps, m=m, M=M, n=n, F=F,
                            d=args.d, x=m / b_c, sd_ivw=sd_ivw)
                for key, (nh, p) in est.items():
                    rows.append({**base, "estimator": key, "draws": len(nh), **metrics(nh, p, m, n)})
                mc = [r for r in rows if r["estimator"] == "E0_original"][-1]["pi_1x"]
                theory.append({**base, "exact": pi_exact_E0(m, M, b_c, args.s, n),
                               "heuristic": pi_heuristic(m, M, b_c, args.s, n), "mc": mc})
        print(f"done {name}  ({time.time() - t0:.0f} s)", flush=True)
    df, th = pd.DataFrame(rows), pd.DataFrame(theory)
    df.to_csv(args.out, index=False)
    th.to_csv(args.out.replace(".csv", "_theory.csv"), index=False)
    pd.set_option("display.width", 250)
    for eps in (1.0, 4.0):
        sub = df[(df.alloc == "A") & (df.eps == eps)]
        for metric in ("zero_rate", "pi_1x", "mae_p"):
            tab = sub.pivot_table(index="scenario", columns="estimator", values=metric)
            print(f"\n== allocation A, eps={eps:g}: {metric} ==")
            print(tab[[c for c in ORDER if c in tab.columns]].round(3).to_string())
    sub = df[df.eps.isin([1.0, 4.0]) & df.estimator.isin(["E0_original", "E3_ivw", "E5_posterior"])]
    print("\n== zero_rate by class-budget fraction ==")
    print(sub.pivot_table(index=["scenario", "eps"], columns=["estimator", "alloc"], values="zero_rate").round(3).to_string())
    th["err_heur"], th["err_mc"] = (th.heuristic - th.exact).abs(), (th.mc - th.exact).abs()
    print(f"\nsingle-class, original mechanism, N=n: max|heuristic-quadrature| = {th.err_heur.max():.4f} "
          f"(mean {th.err_heur.mean():.4f}); max|MC-quadrature| = {th.err_mc.max():.4f}")
    print(f"wrote {args.out}  ({len(df)} rows, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
