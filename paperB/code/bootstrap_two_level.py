"""Two-level bootstrap (data seeds x test cases) for logistic-regression AUROC, recomputing predictions with the
main-run pipeline. Checks that recomputed AUROCs reproduce the saved main-run values."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import csv, sys
from pathlib import Path
import numpy as np
from scipy.stats import rankdata

PAPERB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPERB / "code")); sys.path.insert(0, str(PAPERB.parent / "paper4" / "colab"))
import run_paperB as rp
from run_mst_aim_colab import load_study

RES, TAB = PAPERB / "results", PAPERB / "tables"
ORDER = ["ckd", "heart_disease", "heart_failure", "ilpd", "hepatitis", "cervical_cancer"]
LABEL = dict(ckd="Chronic kidney disease", heart_disease="Heart disease (Cleveland)", heart_failure="Heart failure",
             ilpd="Indian liver patient", hepatitis="Hepatitis", cervical_cancer="Cervical cancer (biopsy)")
SETTINGS = [("real", None, None), ("A1", "A", 1.0), ("B1", "B", 1.0), ("C1", "C", 1.0),
            ("A4", "A", 4.0), ("B4", "B", 4.0), ("C4", "C", 4.0)]


def auc_rows(P, yy):
    pos = yy == 1; n1 = int(pos.sum()); n0 = len(yy) - n1
    R = rankdata(P, axis=-1)
    return (R[..., pos].sum(-1) - n1 * (n1 + 1) / 2) / (n1 * n0)


def main():
    data = {}
    x, y, _, sizes, test, subs = load_study()
    data["ckd"] = (x, y, list(sizes), np.asarray(test), dict(subs), 9)
    for di, name in enumerate(rp.DATASETS):
        x, y, _, sizes, _ = rp.load(name); tr, va, te = rp.split_indices(y)
        data[name] = (x, y, sizes, te, {k: v for k, v in rp.subsets(y, tr).items() if v is not None}, di)
    saved = {}
    with (RES / "run_level.csv").open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["classifier"] == "LR" and r["arm"] == "tstr":
                saved[r["dataset"], r["seed"], r["fraction"], r["variant"], r["epsilon"], r["noise_seed"]] = float(r["auroc"])
    rng, B, maxdiff = np.random.default_rng(2026), 2000, 0.0
    pred = lambda tx, ty, xte, sizes, seed: rp._local_predict(rp._local_train(tx, ty, "LR", sizes, seed), xte)
    lines = [r"\begin{tabular}{llccccccc}", r"\toprule",
             r" & & & \multicolumn{3}{c}{$\varepsilon=1$} & \multicolumn{3}{c}{$\varepsilon=4$} \\",
             r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}", r"Dataset & Frac. & Real & A & B & C & A & B & C \\", r"\midrule"]
    for d in ORDER:
        x, y, sizes, te, subs, di = data[d]; yt = y[te]
        for f in (0.1, 0.25):
            seeds = sorted(s for s, ff in subs if ff == f)
            if not seeds:
                continue
            cells = []
            for lab, v, eps in SETTINGS:
                P = []
                for seed in seeds:
                    ix = subs[seed, f]; tx, ty = x[ix], y[ix]
                    if v is None:
                        P.append([pred(tx, ty, x[te], sizes, seed)]); continue
                    row = []
                    for noise in rp.NOISE:
                        ss = np.random.SeedSequence([noise, seed, rp.FRACTIONS.index(f), rp.EPSILONS.index(eps), rp.VARIANTS.index(v), di])
                        fit = rp.allocate(tx, ty, sizes, eps, v, np.random.RandomState(ss.generate_state(4)))
                        sx, sy = rp.sample(fit, len(ix), seed + int(1000 * f))
                        p = pred(sx, sy, x[te], sizes, seed); row.append(p)
                        k = (d, str(seed), str(f), v, str(eps), str(noise))
                        if k in saved:
                            maxdiff = max(maxdiff, abs(auc_rows(np.asarray(p)[None], yt)[0] - saved[k]))
                    P.append(row)
                P = np.asarray(P, float)
                point = auc_rows(P, yt).mean(axis=1).mean()
                stats, S = [], P.shape[0]
                for _ in range(B):
                    idx = rng.integers(0, len(yt), len(yt))
                    if yt[idx].min() == yt[idx].max():
                        continue
                    sm = auc_rows(P[:, :, idx], yt[idx]).mean(axis=1)
                    stats.append(sm[rng.integers(0, S, S)].mean())
                lo, hi = np.quantile(stats, [0.025, 0.975])
                cells.append(f"{point:.2f}\\,[{lo:.2f}, {hi:.2f}]")
            lines.append(f"{LABEL[d]} & {int(f * 100)}\\% & " + " & ".join(cells) + r" \\")
        print(f"done {d}", flush=True)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_utility_auroc_ci2_LR.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nMax |recomputed - saved main-run AUROC| (new datasets): {maxdiff:.2e}   (expect ~1e-12)")
    print("Wrote tables/table_utility_auroc_ci2_LR.tex")
    print("\n".join(lines[6:-2]))


if __name__ == "__main__":
    main()
