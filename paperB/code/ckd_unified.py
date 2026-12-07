"""Robustness: CKD rerun through the Paper B pipeline (NumPy noise, local classifiers) on Paper 4's locked split."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import collections, csv, sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PAPERB / "code")); sys.path.insert(0, str(PAPERB.parent / "paper4" / "colab"))
import run_paperB as rp
from run_mst_aim_colab import load_study
D_INDEX = 9


def job(noise_seed):
    x, y, _, sizes, test, subs = load_study(); sizes = list(sizes)
    rows = []
    for (seed, f), ix in sorted(subs.items()):
        tx, ty = x[ix], y[ix]
        if noise_seed == rp.NOISE[0]:
            for clf in ("LR", "RF"):
                m = rp._local_metrics(y[test], rp._local_predict(rp._local_train(tx, ty, clf, sizes, seed), x[test]))
                rows.append(dict(seed=seed, fraction=f, classifier=clf, arm="real_only", variant="", epsilon="",
                                 noise_seed="", synthetic_single_class="", brier=m["brier"], auroc=m["auroc"]))
        for vi, v in enumerate(rp.VARIANTS):
            for ei, eps in enumerate(rp.EPSILONS):
                ss = np.random.SeedSequence([noise_seed, seed, rp.FRACTIONS.index(f), ei, vi, D_INDEX])
                fit = rp.allocate(tx, ty, sizes, eps, v, np.random.RandomState(ss.generate_state(4)))
                sx, sy = rp.sample(fit, len(ix), seed + int(1000 * f))
                one = bool(len(np.unique(sy)) < 2)
                for clf in ("LR", "RF"):
                    m = rp._local_metrics(y[test], rp._local_predict(rp._local_train(sx, sy, clf, sizes, seed), x[test]))
                    rows.append(dict(seed=seed, fraction=f, classifier=clf, arm="tstr", variant=v, epsilon=eps,
                                     noise_seed=noise_seed, synthetic_single_class=one, brier=m["brier"], auroc=m["auroc"]))
    return rows


def main():
    rows = []
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 2)) as ex:
        for i, fut in enumerate(as_completed([ex.submit(job, s) for s in rp.NOISE]), 1):
            rows += fut.result(); print(f"{i}/{len(rp.NOISE)} noise seeds done", flush=True)
    out = PAPERB / "results" / "ckd_unified_run_level.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (PAPERB.parent / "paper4" / "results" / "allocation_replicated.csv").open(encoding="utf-8-sig", newline="") as fh:
        old = list(csv.DictReader(fh))

    def summarize(rs):
        col, au = collections.Counter(), collections.defaultdict(list)
        for r in rs:
            if r["classifier"] != "LR" or r["arm"] != "tstr":
                continue
            col[r["variant"]] += str(r["synthetic_single_class"]) == "True"
            if str(r["fraction"]) in ("0.1", "0.25") and float(r["epsilon"]) in (1.0, 4.0):
                au[r["variant"], str(r["fraction"]), float(r["epsilon"])].append(float(r["auroc"]))
        return col, au
    c_old, a_old = summarize(old); c_new, a_new = summarize(rows)
    print("\nCKD single-class synthetic samples (LR fits, of 1000): Paper 4 run vs common pipeline")
    for v in rp.VARIANTS:
        print(f"  {v}: {c_old[v]:>4}  vs  {c_new[v]:>4}")
    print("\nCKD mean LR synthesis-only AUROC: Paper 4 run vs common pipeline")
    diffs = []
    for k in sorted(a_new):
        o, n = np.mean(a_old[k]), np.mean(a_new[k]); diffs.append(abs(o - n))
        print(f"  {k[0]} frac {k[1]:<5} eps {k[2]:g}:  {o:.3f}  vs  {n:.3f}")
    print(f"  largest absolute AUROC difference: {max(diffs):.3f}")


if __name__ == "__main__":
    main()
