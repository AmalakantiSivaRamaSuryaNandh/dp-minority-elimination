"""Paper B robustness analyses addressing reviewer weaknesses.
Usage: python code/fix_weaknesses.py [agreement|gaussian|fidelity|unweighted|intervals|all]"""
import collections
import csv
import math
import sys
from pathlib import Path

import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
P4 = PAPERB.parent / "paper4"
sys.path.insert(0, str(PAPERB / "code"))
sys.path.insert(0, str(P4 / "colab"))
import run_paperB as rp

RES, TAB = PAPERB / "results", PAPERB / "tables"
ORDER = ["ckd", "heart_disease", "heart_failure", "ilpd", "hepatitis", "cervical_cancer"]
LABEL = dict(ckd="Chronic kidney disease", heart_disease="Heart disease (Cleveland)", heart_failure="Heart failure",
             ilpd="Indian liver patient", hepatitis="Hepatitis", cervical_cancer="Cervical cancer (biopsy)")


def read(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write(p, rows):
    with Path(p).open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def all_datasets():
    from run_mst_aim_colab import load_study
    x, y, _, sizes, _, subs = load_study()
    out = {"ckd": (x, y, list(sizes), dict(subs))}
    for name in rp.DATASETS:
        x, y, _, sizes, _ = rp.load(name)
        tr, _, _ = rp.split_indices(y)
        out[name] = (x, y, sizes, {k: v for k, v in rp.subsets(y, tr).items() if v is not None})
    return out


# ---------------------------------------------------------------- 1. agreement without trivial zeros
def agreement():
    cond = collections.defaultdict(lambda: [0, 0, 0.0])
    for r in read(RES / "collapse_independent_draws.csv"):
        c = cond[r["dataset"], r["variant"], r["fraction"], r["epsilon"]]
        c[0] += int(r["collapsed"]); c[1] += int(r["draws"]); c[2] = float(r["predicted"])
    pred = np.array([v[2] for v in cond.values()]); obs = np.array([v[0] / v[1] for v in cond.values()])
    out = []
    print("\n[agreement] predicted vs observed collapse (independent draws)")
    for label, keep in (("all", np.ones_like(pred, bool)), ("predicted>=0.01", pred >= 0.01), ("predicted>=0.05", pred >= 0.05)):
        p, o = pred[keep], obs[keep]
        slope, intercept = np.polyfit(p, o, 1)
        row = dict(subset=label, n=int(keep.sum()), r=round(float(np.corrcoef(p, o)[0, 1]), 3),
                   mae=round(float(np.mean(np.abs(p - o))), 4), slope=round(float(slope), 3), intercept=round(float(intercept), 4))
        out.append(row)
        print(f"  {label:<16} n={row['n']:>3}  r={row['r']:.3f}  MAE={row['mae']:.4f}  slope={row['slope']:.3f}  intercept={row['intercept']:+.4f}")
    write(RES / "collapse_agreement.csv", out)


# ---------------------------------------------------------------- 2. Gaussian-mechanism extension
def gaussian():
    Phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    logd = math.log(1e9)
    rows = []
    for r in read(RES / "collapse_theory_vs_observed.csv"):
        if r["variant"] != "A":
            continue
        m, F, eps = int(r["m_minority"]), int(r["F"]), float(r["epsilon"])
        d = F + 1
        x = m * eps / (2 * d)
        sig_eq = math.sqrt(d / (eps ** 2 / 2))                       # zCDP rho=eps^2/2 split equally, L2 sens sqrt(2)
        rho_mst = (math.sqrt(eps + logd) - math.sqrt(logd)) ** 2      # approx (eps, delta=1e-9) -> rho
        sig_mst = math.sqrt(3 * d / (2 * rho_mst))                    # MST one-way marginals, weights 1/sqrt(d)
        rows.append(dict(dataset=r["dataset"], F=F, fraction=r["fraction"], epsilon=eps, m_minority=m,
                         p_elim_laplace_equal=round(0.5 * math.exp(-x), 4),
                         sigma_gauss_equal=round(sig_eq, 2), p_elim_gauss_equal=round(Phi(-m / sig_eq), 4),
                         sigma_mst_oneway=round(sig_mst, 2), p_elim_mst_oneway=round(Phi(-m / sig_mst), 4),
                         observed_rate_A=r["observed_rate"]))
    write(RES / "gaussian_extension.csv", rows)
    print("\n[gaussian] probability that noise eliminates the minority count, fraction 10% (hepatitis 25%), eps=1 and 4")
    print(f'  {"dataset":<16}{"eps":>5}{"m":>5}{"Laplace eq":>12}{"Gauss eq":>10}{"MST 1-way":>11}{"MST sigma":>11}')
    for r in rows:
        smallest = "0.25" if r["dataset"] == "hepatitis" else "0.1"
        if r["fraction"] == smallest and r["epsilon"] in (1.0, 4.0):
            print(f'  {r["dataset"]:<16}{r["epsilon"]:>5g}{r["m_minority"]:>5}{r["p_elim_laplace_equal"]:>12.3f}'
                  f'{r["p_elim_gauss_equal"]:>10.3f}{r["p_elim_mst_oneway"]:>11.3f}{r["sigma_mst_oneway"]:>11.1f}')


# ---------------------------------------------------------------- 3. fidelity: class-proportion error and feature-marginal TV
def fidelity(draws=10):
    out = []
    for di, (name, (x, y, sizes, subs)) in enumerate(all_datasets().items()):
        for (seed, f), ix in sorted(subs.items()):
            tx, ty, n = x[ix], y[ix], len(ix)
            real_m = [np.bincount(tx[:, j], minlength=k) / n for j, k in enumerate(sizes)]
            for vi, v in enumerate(rp.VARIANTS):
                for ei, eps in enumerate(rp.EPSILONS):
                    ce, tv = [], []
                    for d in range(draws):
                        a, b = np.random.SeedSequence([7000 + d, seed, rp.FRACTIONS.index(f), ei, vi, di]).spawn(2)
                        fit = rp.allocate(tx, ty, sizes, eps, v, np.random.RandomState(a.generate_state(4)))
                        sx, sy = rp.sample(fit, n, int(b.generate_state(1)[0]))
                        ce.append(abs(sy.mean() - ty.mean()))
                        tv.append(np.mean([0.5 * np.abs(np.bincount(sx[:, j], minlength=k) / n - real_m[j]).sum()
                                           for j, k in enumerate(sizes)]))
                    out.append(dict(dataset=name, seed=seed, fraction=f, variant=v, epsilon=eps,
                                    class_prop_error=round(float(np.mean(ce)), 4), feature_tv=round(float(np.mean(tv)), 4)))
        print(f"  fidelity done: {name}", flush=True)
    write(RES / "fidelity.csv", out)
    agg = collections.defaultdict(lambda: [[], []])
    for r in out:
        if r["fraction"] in (0.1, 0.25) and r["epsilon"] in (1.0, 4.0):
            agg[r["dataset"], r["variant"]][0].append(r["class_prop_error"])
            agg[r["dataset"], r["variant"]][1].append(r["feature_tv"])
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r" & \multicolumn{3}{c}{Class-proportion error} & \multicolumn{3}{c}{Feature-marginal TV} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}", r"Dataset & A & B & C & A & B & C \\", r"\midrule"]
    print("\n[fidelity] mean over 10%/25% fractions and eps 1, 4")
    print(f'  {"dataset":<16}{"classerr A":>11}{"B":>7}{"C":>7}{"featTV A":>10}{"B":>7}{"C":>7}')
    for d in ORDER:
        ce = [np.mean(agg[d, v][0]) for v in rp.VARIANTS]
        tv = [np.mean(agg[d, v][1]) for v in rp.VARIANTS]
        print(f"  {d:<16}{ce[0]:>11.3f}{ce[1]:>7.3f}{ce[2]:>7.3f}{tv[0]:>10.3f}{tv[1]:>7.3f}{tv[2]:>7.3f}")
        lines.append(f"{LABEL[d]} & " + " & ".join(f"{v:.3f}" for v in ce + tv) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_fidelity.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- 4. unweighted logistic regression on identical synthetic samples
def unweighted(noise_seeds=rp.NOISE[:5]):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.preprocessing import OneHotEncoder

    def fit_pred(xtr, ytr, xte, sizes, seed):
        if len(np.unique(ytr)) < 2:
            return np.full(len(xte), float(ytr.mean()))
        enc = OneHotEncoder(categories=[np.arange(k) for k in sizes], sparse_output=False, handle_unknown="error")
        model = LogisticRegression(C=1, max_iter=2000, random_state=seed).fit(enc.fit_transform(xtr), ytr)
        return model.predict_proba(enc.transform(xte))[:, list(model.classes_).index(1)]

    main = {}
    for r in read(RES / "run_level.csv"):
        if r["arm"] == "tstr" and r["classifier"] == "LR":
            main[r["dataset"], r["seed"], r["fraction"], r["variant"], r["epsilon"], r["noise_seed"]] = r["synthetic_single_class"]
    rows, mismatch = [], 0
    for di, name in enumerate(rp.DATASETS):
        x, y, _, sizes, _ = rp.load(name)
        tr, va, te = rp.split_indices(y)
        for (seed, f), ix in rp.subsets(y, tr).items():
            if ix is None:
                continue
            tx, ty = x[ix], y[ix]
            p = fit_pred(tx, ty, x[te], sizes, seed)
            rows.append(dict(dataset=name, seed=seed, fraction=f, arm="real_only", variant="", epsilon="", noise_seed="",
                             brier=round(float(brier_score_loss(y[te], p)), 5), auroc=round(float(roc_auc_score(y[te], p)), 5)))
            for noise in noise_seeds:
                for vi, v in enumerate(rp.VARIANTS):
                    for ei, eps in enumerate(rp.EPSILONS):
                        ss = np.random.SeedSequence([noise, seed, rp.FRACTIONS.index(f), ei, vi, di])
                        fit = rp.allocate(tx, ty, sizes, eps, v, np.random.RandomState(ss.generate_state(4)))
                        sx, sy = rp.sample(fit, len(ix), seed + int(1000 * f))
                        one = str(bool(len(np.unique(sy)) < 2))
                        mismatch += main.get((name, str(seed), str(f), v, str(eps), str(noise))) != one
                        p = fit_pred(sx, sy, x[te], sizes, seed)
                        rows.append(dict(dataset=name, seed=seed, fraction=f, arm="tstr", variant=v, epsilon=eps, noise_seed=noise,
                                         brier=round(float(brier_score_loss(y[te], p)), 5), auroc=round(float(roc_auc_score(y[te], p)), 5)))
        print(f"  unweighted done: {name}", flush=True)
    write(RES / "unweighted_lr.csv", rows)
    print(f"\n[unweighted] synthetic samples reproduced from main run: collapse-flag mismatches = {mismatch} (expect 0)")
    noinfo = {r["dataset"]: float(r["brier_train_prevalence"]) for r in read(RES / "no_information_by_dataset.csv")}
    weighted = collections.defaultdict(list)
    for r in read(RES / "run_level.csv"):
        if r["arm"] == "real_only" and r["classifier"] == "LR":
            weighted[r["dataset"], r["fraction"]].append(float(r["brier"]))
    cell = collections.defaultdict(list)
    for r in rows:
        key = (r["dataset"], str(r["fraction"]), "real" if r["arm"] == "real_only" else f'{r["variant"]}{r["epsilon"]:g}')
        cell[key].append(r["brier"])
    print(f'  {"dataset":<16}{"frac":<6}{"no-info":>8}{"real(w)":>9}{"real(u)":>9}{"A4(u)":>8}{"B4(u)":>8}{"C4(u)":>8}')
    for d in rp.DATASETS:
        for f in ("0.1", "0.25"):
            if not cell.get((d, f, "real")):
                continue
            vals = [np.mean(cell[d, f, k]) for k in ("real", "A4", "B4", "C4")]
            print(f'  {d:<16}{f:<6}{noinfo[d]:>8.3f}{np.mean(weighted[d, f]):>9.3f}' + "".join(f"{v:>9.3f}" if i == 0 else f"{v:>8.3f}" for i, v in enumerate(vals)))


# ---------------------------------------------------------------- 5. AUROC with bootstrap intervals over data seeds (LR and RF)
def intervals():
    rows = read(RES / "run_level.csv")
    for r in read(P4 / "results" / "allocation_replicated.csv"):
        r["dataset"] = "ckd"; rows.append(r)
    for r in read(P4 / "results" / "baseline_run_level.csv"):
        if r["arm"] == "real_only":
            r["dataset"] = "ckd"; rows.append(r)
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        if r["fraction"] not in ("0.1", "0.25"):
            continue
        if r["arm"] == "real_only":
            k = "real"
        elif r["arm"] == "tstr" and r["epsilon"] in ("1.0", "4.0"):
            k = f'{r["variant"]}{float(r["epsilon"]):g}'
        else:
            continue
        per[r["dataset"], r["fraction"], r["classifier"], k][r["seed"]].append(float(r["auroc"]))
    rng = np.random.default_rng(2026)
    cols = ["real", "A1", "B1", "C1", "A4", "B4", "C4"]
    for clf in ("LR", "RF"):
        lines = [r"\begin{tabular}{llccccccc}", r"\toprule",
                 r" & & & \multicolumn{3}{c}{$\varepsilon=1$} & \multicolumn{3}{c}{$\varepsilon=4$} \\",
                 r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}", r"Dataset & Frac. & Real & A & B & C & A & B & C \\", r"\midrule"]
        for d in ORDER:
            for f in ("0.1", "0.25"):
                cells = []
                for c in cols:
                    seeds = per.get((d, f, clf, c))
                    if not seeds:
                        cells.append("--"); continue
                    v = np.array([np.mean(s) for s in seeds.values()])
                    b = v[rng.integers(0, len(v), (10000, len(v)))].mean(axis=1)
                    lo, hi = np.quantile(b, [0.025, 0.975])
                    cells.append(f"{v.mean():.2f}\\,[{lo:.2f}, {hi:.2f}]")
                if any(c != "--" for c in cells):
                    lines.append(f"{LABEL[d]} & {int(float(f) * 100)}\\% & " + " & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        (TAB / f"table_utility_auroc_ci_{clf}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n[intervals] wrote tables/table_utility_auroc_ci_LR.tex and tables/table_utility_auroc_ci_RF.tex")


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in (("agreement", agreement), ("gaussian", gaussian), ("intervals", intervals),
                     ("fidelity", fidelity), ("unweighted", unweighted)):
        if task in (name, "all"):
            fn()
