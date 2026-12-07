"""Deeper checks: closed-form collapse approximation (#1), synthetic sample size (#2),
smoothing constant (#6), cervical-cancer allocation B re-test (#7)."""
import collections, csv, math, sys
from pathlib import Path
import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPERB / "code"))
sys.path.insert(0, str(PAPERB.parent / "paper4" / "colab"))
import run_paperB as rp
from run_mst_aim_colab import load_study

RES = PAPERB / "results"


def read(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write(p, rows):
    with Path(p).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# class counts per dataset and fraction (identical across seeds: subsets are stratified)
cnt = {}
def add(name, y, sizes, subs):
    for (seed, f), ix in subs.items():
        if ix is not None and (name, f) not in cnt:
            ty = y[ix]; n1 = int(ty.sum()); n0 = len(ty) - n1
            cnt[name, f] = dict(F=len(sizes), nmin=min(n0, n1), nmaj=max(n0, n1), n=len(ty))
x, y, _, sizes, _, subs = load_study(); add("ckd", y, list(sizes), subs)
for name in rp.DATASETS:
    x, y, _, sizes, _ = rp.load(name); tr, _, _ = rp.split_indices(y); add(name, y, sizes, rp.subsets(y, tr))


def eps_class(v, eps, F):
    return eps / (F + 1) if v == "A" else eps / 2


# ---------- #1 closed-form approximation vs independent-draw observations ----------
def closed_form(v, eps, c, s=0.5):
    n, a, M = c["n"], c["nmin"], c["nmaj"]
    if v == "C":
        p = (a + s) / (n + 2 * s); return p ** n + (1 - p) ** n
    b = 2 / eps_class(v, eps, c["F"])
    return 0.5 * math.exp(-a / b) * (1 - s / (M + 2 * s)) ** n + 0.5 * math.exp(-M / b) * (1 - s / (a + 2 * s)) ** n

obs = collections.defaultdict(lambda: [0, 0, 0.0])
for r in read(RES / "collapse_independent_draws.csv"):
    o = obs[r["dataset"], r["variant"], r["fraction"], r["epsilon"]]
    o[0] += int(r["collapsed"]); o[1] += int(r["draws"]); o[2] = float(r["predicted"])
rows = []
for (d, v, f, e), (k, n, mc) in obs.items():
    cf = closed_form(v, float(e), cnt[d, float(f)])
    rows.append(dict(dataset=d, variant=v, fraction=f, epsilon=e, observed=k / n, draws=n, mc_pred=mc, closed_form=round(cf, 5)))
write(RES / "deep_closed_form.csv", rows)
o = np.array([r["observed"] for r in rows]); cfp = np.array([r["closed_form"] for r in rows])
print("[#1] closed-form approximation (no simulation) vs observed, independent draws")
for label, keep in (("all", np.ones_like(o, bool)), ("closed-form or observed >= 0.01", (o >= .01) | (cfp >= .01))):
    sl, ic = np.polyfit(cfp[keep], o[keep], 1)
    print(f"  {label:<32} n={keep.sum():>3}  r={np.corrcoef(cfp[keep], o[keep])[0, 1]:.3f}  "
          f"MAE={np.mean(np.abs(cfp[keep] - o[keep])):.4f}  slope={sl:.3f}  intercept={ic:+.4f}")
tot = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
for r in rows:
    t = tot[r["dataset"], r["variant"]]; t[0] += r["observed"] * r["draws"]; t[1] += r["closed_form"] * r["draws"]; t[2] += r["mc_pred"] * r["draws"]
print(f'  {"dataset":<16}{"var":<5}{"observed":>9}{"closed-form":>12}{"MC":>8}')
for (d, v), (a, b, c) in sorted(tot.items()):
    print(f"  {d:<16}{v:<5}{a:>9.0f}{b:>12.1f}{c:>8.1f}")

# ---------- #2 synthetic sample size and #6 smoothing (allocation A, smallest fraction) ----------
rng = np.random.default_rng(2026); D = 20000
nsyn, smooth = [], []
for d in ["ckd", *rp.DATASETS]:
    f = 0.25 if d == "hepatitis" else 0.1
    c = cnt[d, f]
    for eps in rp.EPSILONS:
        b = 2 * (c["F"] + 1) / eps
        L = rng.laplace(0, b, (D, 2))
        raw_min = c["nmin"] + L[:, 0]
        cm, cM = np.maximum(raw_min, 0), np.maximum(c["nmaj"] + L[:, 1], 0)
        elim = raw_min <= 0
        pmin = (cm + .5) / (cm + cM + 1)
        row = dict(dataset=d, fraction=f, epsilon=eps, n=c["n"], true_minority_share=round(c["nmin"] / c["n"], 3),
                   elimination=round(float(elim.mean()), 4),
                   minority_share_if_eliminated=round(float(pmin[elim].mean()), 4) if elim.any() else "")
        for mult in (1, 5, 20):
            N = mult * c["n"]; k = rng.binomial(N, pmin)
            row[f"collapse_{mult}x"] = round(float(((k == 0) | (k == N)).mean()), 4)
        nsyn.append(row)
        srow = dict(dataset=d, fraction=f, epsilon=eps)
        srow["collapse_s0.5"] = row["collapse_1x"]
        for s in (0.1, 1.0):
            p = (cm + s) / (cm + cM + 2 * s); k = rng.binomial(c["n"], p)
            srow[f"collapse_s{s:g}"] = round(float(((k == 0) | (k == c["n"])).mean()), 4)
        smooth.append(srow)
write(RES / "deep_synthetic_size.csv", nsyn); write(RES / "deep_smoothing.csv", smooth)
print("\n[#2] allocation A, smallest fraction: elimination vs collapse at 1x/5x/20x synthetic size (eps 1 and 4)")
print(f'  {"dataset":<16}{"eps":>4}{"elim":>7}{"coll 1x":>9}{"5x":>7}{"20x":>7}{"true share":>12}{"share|elim":>12}')
for r in nsyn:
    if r["epsilon"] in (1.0, 4.0):
        print(f'  {r["dataset"]:<16}{r["epsilon"]:>4g}{r["elimination"]:>7.3f}{r["collapse_1x"]:>9.3f}{r["collapse_5x"]:>7.3f}'
              f'{r["collapse_20x"]:>7.3f}{r["true_minority_share"]:>12.3f}{str(r["minority_share_if_eliminated"]):>12}')
print("\n[#6] collapse at 1x by smoothing constant s (eps 1 and 4)")
for r in smooth:
    if r["epsilon"] in (1.0, 4.0):
        print(f'  {r["dataset"]:<16}{r["epsilon"]:>4g}   s=0.1: {r["collapse_s0.1"]:.3f}   s=0.5: {r["collapse_s0.5"]:.3f}   s=1: {r["collapse_s1"]:.3f}')

# ---------- #7 cervical cancer, allocation B: 2,000 draws per condition through rp.allocate ----------
x, y, _, sizes, _ = rp.load("cervical_cancer"); tr, _, _ = rp.split_indices(y)
subs = rp.subsets(y, tr)
pred = {(r["fraction"], r["epsilon"]): float(r["predicted_single_class"]) for r in read(RES / "collapse_theory_vs_observed.csv")
        if r["dataset"] == "cervical_cancer" and r["variant"] == "B"}
print("\n[#7] cervical cancer, allocation B: observed vs predicted with 2,000 independent draws per condition")
K = E = V = 0
for f in rp.FRACTIONS:
    ix = subs.get((rp.SEEDS[0], f))
    if ix is None:
        continue
    tx, ty, n = x[ix], y[ix], len(ix)
    for ei, eps in enumerate(rp.EPSILONS):
        k = 0
        for d in range(2000):
            a, b = np.random.SeedSequence([9100 + d, rp.FRACTIONS.index(f), ei, 77]).spawn(2)
            fit = rp.allocate(tx, ty, sizes, eps, "B", np.random.RandomState(a.generate_state(4)))
            lab = np.random.default_rng(b).choice(2, size=n, p=fit["class_probabilities"])
            k += int(len(np.unique(lab)) < 2)
        p = pred[str(f), str(eps)]; K += k; E += 2000 * p; V += 2000 * p * (1 - p)
        if p > 0.001 or k:
            print(f"  fraction {f:<5} eps {eps:<4g} observed {k:>4}/2000   expected {2000 * p:7.1f}")
print(f"  TOTAL observed {K}   expected {E:.1f}   z = {(K - E) / math.sqrt(V):+.2f}")
