"""Paper B: budget-allocation benchmark (variants A/B/C) on five public UCI clinical datasets.

Reuses Paper 4's classifiers and metrics (paper4/code/run_study.py) when importable, so results are
comparable with the CKD study. Bins are fixed in advance from clinical reference ranges and broad
physiological limits; they are not computed from the data.
Usage:
  python code/run_paperB.py --check
  python code/run_paperB.py --run [--workers N] [--datasets name1,name2]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import collections
import csv
import hashlib
import json
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
RAW = PAPERB / "data" / "raw"
P4CODE = PAPERB.parent / "paper4" / "code"

SPLIT_SEED = 20261025
SEEDS = (11, 23, 37, 53, 71)
FRACTIONS = (1.0, 0.5, 0.25, 0.1)
EPSILONS = (0.5, 1.0, 2.0, 4.0, 8.0)
NOISE = tuple(range(1001, 1011))
VARIANTS = ("A", "B", "C")
MIN_CLASS = 3
METRICS = ("brier", "auroc", "auprc", "log_loss", "accuracy_at_0_5")
FIELDS = ["dataset", "seed", "fraction", "train_rows", "train_pos", "test_rows", "classifier", "arm",
          "variant", "epsilon", "noise_seed", "gate_choice", "synthetic_single_class",
          "single_class_fallback", *METRICS]

# ---------------------------------------------------------------- classifiers (Paper 4)
sys.path.insert(0, str(P4CODE))
sys.modules.setdefault("runtime", SimpleNamespace(ROOT=PAPERB.parent))
try:
    from run_study import metrics as _metrics, predict as _predict, train_model as _train
    CLASSIFIER_IMPL = "paper4/code/run_study.py (train_model, predict, metrics)"
except Exception as exc:  # fall back to protocol.json definitions
    CLASSIFIER_IMPL = f"local protocol.json re-implementation (run_study import failed: {type(exc).__name__}: {exc})"
    _train = _predict = _metrics = None


def _local_train(x, y, classifier, sizes, seed):
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import OneHotEncoder
    enc = OneHotEncoder(categories=[np.arange(k) for k in sizes], sparse_output=False, handle_unknown="error")
    X = enc.fit_transform(x)
    if len(np.unique(y)) < 2:
        model = DummyClassifier(strategy="prior")
    elif classifier == "LR":
        model = LogisticRegression(C=1, max_iter=2000, class_weight="balanced", random_state=seed)
    else:
        model = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced",
                                       n_jobs=1, random_state=seed)
    model.fit(X, y)
    return enc, model


def _local_predict(bundle, x):
    enc, model = bundle
    p = model.predict_proba(enc.transform(x))
    classes = list(model.classes_)
    return p[:, classes.index(1)] if 1 in classes else np.zeros(len(x))


def _local_metrics(y, p):
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    p = np.asarray(p, float)
    return dict(brier=float(brier_score_loss(y, p)), auroc=float(roc_auc_score(y, p)),
                auprc=float(average_precision_score(y, p)),
                log_loss=float(log_loss(y, np.clip(p, 1e-15, 1 - 1e-15), labels=[0, 1])),
                accuracy_at_0_5=float(np.mean((p >= 0.5) == y)))


if _train is None:
    _train, _predict, _metrics = _local_train, _local_predict, _local_metrics

# ---------------------------------------------------------------- privacy noise
try:
    from diffprivlib.mechanisms import Laplace as _DPLaplace

    def laplace(values, budget, stream):
        mech = _DPLaplace(epsilon=budget, sensitivity=2, random_state=stream)
        return np.array([mech.randomise(float(v)) for v in values.flat]).reshape(values.shape)
    NOISE_IMPL = "diffprivlib.mechanisms.Laplace (sensitivity 2), seeded RandomState"
except ImportError:
    def laplace(values, budget, stream):
        return values + stream.laplace(0.0, 2.0 / budget, size=values.shape)
    NOISE_IMPL = "numpy RandomState.laplace, scale 2/budget (diffprivlib not installed)"

# ---------------------------------------------------------------- datasets and fixed bins
B01 = ["0", "1"]
B12 = ["1", "2"]
DATASETS = {
    "heart_disease": dict(
        file="heart_disease/processed.cleveland.data",
        columns=["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang",
                 "oldpeak", "slope", "ca", "thal", "num"],
        target="num", label=lambda v: int(float(v) > 0), exclude=[],
        numeric=dict(age=list(range(0, 111, 10)), trestbps=list(range(0, 251, 25)),
                     chol=list(range(0, 601, 50)), thalach=list(range(0, 251, 25)),
                     oldpeak=[0, .5, 1, 1.5, 2, 3, 4, 6, 10]),
        categorical=dict(sex=B01, cp=["1", "2", "3", "4"], fbs=B01, restecg=["0", "1", "2"], exang=B01,
                         slope=["1", "2", "3"], ca=["0", "1", "2", "3"], thal=["3", "6", "7"])),
    "heart_failure": dict(
        file="heart_failure/heart_failure_clinical_records_dataset.csv", columns=None,
        target="DEATH_EVENT", label=lambda v: int(float(v)), exclude=["time"],
        numeric={"age": list(range(0, 111, 10)),
                 "creatinine_phosphokinase": [0, 100, 200, 300, 500, 1000, 2000, 5000, 10000],
                 "ejection_fraction": list(range(0, 81, 10)),
                 "platelets": [0, 100000, 150000, 200000, 250000, 300000, 400000, 500000, 1000000],
                 "serum_creatinine": [0, .5, 1, 1.5, 2, 3, 5, 10, 20],
                 "serum_sodium": [100, 125, 130, 135, 140, 145, 150, 170]},
        categorical={"anaemia": B01, "diabetes": B01, "high_blood_pressure": B01, "sex": B01, "smoking": B01}),
    "ilpd": dict(
        file="ilpd/Indian Liver Patient Dataset (ILPD).csv",
        columns=["Age", "Gender", "TB", "DB", "Alkphos", "Sgpt", "Sgot", "TP", "ALB", "AG_Ratio", "Selector"],
        target="Selector", label=lambda v: {"1": 1, "2": 0}[format(float(v), "g")], exclude=[],
        numeric={"Age": list(range(0, 101, 10)), "TB": [0, .5, 1, 1.5, 2, 3, 5, 10, 20, 50, 100],
                 "DB": [0, .25, .5, 1, 2, 5, 10, 20, 50], "Alkphos": [0, 100, 150, 200, 300, 500, 1000, 3000],
                 "Sgpt": [0, 20, 40, 60, 100, 200, 500, 1000, 3000],
                 "Sgot": [0, 20, 40, 60, 100, 200, 500, 1000, 5000], "TP": [0, 4, 5, 6, 7, 8, 10, 12],
                 "ALB": [0, 2, 2.5, 3, 3.5, 4, 4.5, 6], "AG_Ratio": [0, .5, .75, 1, 1.25, 1.5, 2, 3]},
        categorical={"Gender": ["male", "female"]}),
    "hepatitis": dict(
        file="hepatitis/hepatitis.data",
        columns=["Class", "AGE", "SEX", "STEROID", "ANTIVIRALS", "FATIGUE", "MALAISE", "ANOREXIA",
                 "LIVER_BIG", "LIVER_FIRM", "SPLEEN_PALPABLE", "SPIDERS", "ASCITES", "VARICES",
                 "BILIRUBIN", "ALK_PHOSPHATE", "SGOT", "ALBUMIN", "PROTIME", "HISTOLOGY"],
        target="Class", label=lambda v: {"1": 1, "2": 0}[format(float(v), "g")], exclude=[],
        numeric={"AGE": list(range(0, 91, 10)), "BILIRUBIN": [0, .5, 1, 1.5, 2, 3, 5, 10],
                 "ALK_PHOSPHATE": [0, 50, 100, 150, 200, 300, 500],
                 "SGOT": [0, 20, 40, 60, 100, 200, 500, 1000], "ALBUMIN": [0, 2, 2.5, 3, 3.5, 4, 4.5, 7],
                 "PROTIME": [0, 20, 40, 60, 80, 100]},
        categorical={k: B12 for k in ["SEX", "STEROID", "ANTIVIRALS", "FATIGUE", "MALAISE", "ANOREXIA",
                                      "LIVER_BIG", "LIVER_FIRM", "SPLEEN_PALPABLE", "SPIDERS", "ASCITES",
                                      "VARICES", "HISTOLOGY"]}),
    "cervical_cancer": dict(
        file="cervical_cancer/risk_factors_cervical_cancer.csv", columns=None,
        target="Biopsy", label=lambda v: int(float(v)), exclude=["Hinselmann", "Schiller", "Citology"],
        numeric={"Age": list(range(0, 91, 10)), "Number of sexual partners": [0, 1, 2, 3, 4, 5, 10, 30],
                 "First sexual intercourse": [0, 12, 14, 16, 18, 20, 25, 40],
                 "Num of pregnancies": [0, 1, 2, 3, 4, 5, 12], "Smokes (years)": [0, 1, 5, 10, 20, 40],
                 "Smokes (packs/year)": [0, 1, 5, 10, 20, 40],
                 "Hormonal Contraceptives (years)": [0, 1, 2, 5, 10, 30], "IUD (years)": [0, 1, 2, 5, 10, 20],
                 "STDs (number)": [0, 1, 2, 3, 5], "STDs: Number of diagnosis": [0, 1, 2, 4],
                 "STDs: Time since first diagnosis": [0, 1, 2, 5, 10, 25],
                 "STDs: Time since last diagnosis": [0, 1, 2, 5, 10, 25]},
        categorical={k: B01 for k in ["Smokes", "Hormonal Contraceptives", "IUD", "STDs",
                                      "STDs:condylomatosis", "STDs:cervical condylomatosis",
                                      "STDs:vaginal condylomatosis", "STDs:vulvo-perineal condylomatosis",
                                      "STDs:syphilis", "STDs:pelvic inflammatory disease",
                                      "STDs:genital herpes", "STDs:molluscum contagiosum", "STDs:AIDS",
                                      "STDs:HIV", "STDs:Hepatitis B", "STDs:HPV", "Dx:Cancer", "Dx:CIN",
                                      "Dx:HPV", "Dx"]}),
}


def clean(v):
    v = str(v).strip().lower().replace("\t", "")
    return "" if v in ("", "nan", "?", "none") else v


def norm(v):
    try:
        return format(float(v), "g")
    except ValueError:
        return v


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_rows(spec):
    with (RAW / spec["file"]).open(encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    if spec["columns"]:
        names = spec["columns"]
        try:
            float(rows[0][0])
        except ValueError:
            rows = rows[1:]
    else:
        names, rows = [c.strip() for c in rows[0]], rows[1:]
    bad = [i for i, r in enumerate(rows) if len(r) != len(names)]
    if bad:
        raise ValueError(f"{spec['file']}: {len(bad)} rows have the wrong number of columns (first: row {bad[0]})")
    return names, rows


def load(name):
    spec = DATASETS[name]
    names, rows = read_rows(spec)
    feats = list(spec["numeric"]) + list(spec["categorical"])
    expected = set(feats) | {spec["target"]} | set(spec["exclude"])
    if set(names) != expected:
        raise ValueError(f"{name}: column mismatch\n  in spec, not in file: {sorted(expected - set(names))}"
                         f"\n  in file, not in spec: {sorted(set(names) - expected)}")
    idx = {n: i for i, n in enumerate(names)}
    sizes = [len(spec["numeric"][f]) if f in spec["numeric"] else len(spec["categorical"][f]) + 2 for f in feats]
    X, Y, seen = [], [], set()
    stats = dict(raw_rows=len(rows), exact_duplicate_rows_removed=0, out_of_range_values=0,
                 unknown_category_values=0, missing_cells=0)
    for r in rows:
        key = tuple(clean(v) for v in r)
        if key in seen:
            stats["exact_duplicate_rows_removed"] += 1
            continue
        seen.add(key)
        codes = []
        for f in feats:
            raw = clean(r[idx[f]])
            if not raw:
                codes.append(0)
                stats["missing_cells"] += 1
            elif f in spec["numeric"]:
                e = np.asarray(spec["numeric"][f], float)
                v = float(raw)
                if v < e[0] or v > e[-1]:
                    stats["out_of_range_values"] += 1
                codes.append(1 + int(np.searchsorted(e[1:-1], np.clip(v, e[0], e[-1]), side="right")))
            else:
                vals, raw = spec["categorical"][f], norm(raw)
                if raw in vals:
                    codes.append(1 + vals.index(raw))
                else:
                    codes.append(len(vals) + 1)
                    stats["unknown_category_values"] += 1
        X.append(codes)
        Y.append(spec["label"](clean(r[idx[spec["target"]]])))
    stats["retained_rows"] = len(X)
    return np.asarray(X, int), np.asarray(Y, int), feats, sizes, stats


def split_indices(y):
    rng = np.random.default_rng(SPLIT_SEED)
    tr, va, te = [], [], []
    for c in (0, 1):
        idx = rng.permutation(np.flatnonzero(y == c))
        nt = nv = int(round(0.2 * len(idx)))
        te += idx[:nt].tolist()
        va += idx[nt:nt + nv].tolist()
        tr += idx[nt + nv:].tolist()
    return np.array(sorted(tr)), np.array(sorted(va)), np.array(sorted(te))


def subsets(y, tr):
    out = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        order = {c: rng.permutation(tr[y[tr] == c]) for c in (0, 1)}
        for f in FRACTIONS:
            counts = {c: round(len(v) * f) for c, v in order.items()}
            out[seed, f] = None if min(counts.values()) < MIN_CLASS else \
                np.concatenate([order[c][:counts[c]] for c in (0, 1)])
    return out


# ---------------------------------------------------------------- synthesis (as Paper 4)
def vectors(x, y, sizes):
    out = [np.bincount(y, minlength=2).astype(float)]
    for j, k in enumerate(sizes):
        joint = np.zeros((2, k))
        for c in (0, 1):
            joint[c] = np.bincount(x[y == c, j], minlength=k)
        out.append(joint)
    return out


def allocate(x, y, sizes, eps, variant, stream):
    F = len(sizes)
    if variant == "A":
        budgets = [eps / (F + 1)] * (F + 1)
    elif variant == "B":
        budgets = [eps / 2] + [eps / (2 * F)] * F
    else:  # C: class counts released without noise
        budgets = [0.0] + [eps / F] * F
    san = []
    for values, b in zip(vectors(x, y, sizes), budgets, strict=True):
        if b:
            values = laplace(values, b, stream)
        san.append(np.maximum(values, 0) + .5)
    return dict(class_probabilities=san[0] / san[0].sum(),
                feature_probabilities=[v / v.sum(axis=1, keepdims=True) for v in san[1:]], sizes=sizes)


def sample(model, n, seed):
    rng = np.random.default_rng(seed)
    y = rng.choice(2, size=n, p=model["class_probabilities"])
    x = np.empty((n, len(model["sizes"])), int)
    for j, k in enumerate(model["sizes"]):
        probs = np.asarray(model["feature_probabilities"][j])
        for c in (0, 1):
            m = y == c
            x[m, j] = rng.choice(k, size=int(m.sum()), p=probs[c])
    return x, y


def observed(m):
    return {k: float(m[k]) for k in METRICS}


def run_job(name, noise_seed):
    x, y, feats, sizes, _ = load(name)
    tr, va, te = split_indices(y)
    d_index = list(DATASETS).index(name)
    rows = []
    for (seed, f), chosen in subsets(y, tr).items():
        if chosen is None:
            continue
        tx, ty = x[chosen], y[chosen]
        base = {}
        for clf in ("LR", "RF"):
            model = _train(tx, ty, clf, sizes, seed)
            base[clf] = (_metrics(y[va], _predict(model, x[va])), _metrics(y[te], _predict(model, x[te])))
        common = dict(dataset=name, seed=seed, fraction=f, train_rows=len(chosen), train_pos=int(ty.sum()),
                      test_rows=len(te))
        if noise_seed == NOISE[0]:
            for clf, (_, bt) in base.items():
                rows.append(dict(common, classifier=clf, arm="real_only", variant="", epsilon="", noise_seed="",
                                 gate_choice="", synthetic_single_class="", single_class_fallback="",
                                 **observed(bt)))
        for variant in VARIANTS:
            for eps in EPSILONS:
                ss = np.random.SeedSequence([noise_seed, seed, FRACTIONS.index(f), EPSILONS.index(eps),
                                             VARIANTS.index(variant), d_index])
                fit = allocate(tx, ty, sizes, eps, variant, np.random.RandomState(ss.generate_state(4)))
                sx, sy = sample(fit, len(chosen), seed + int(1000 * f))
                one = bool(len(np.unique(sy)) < 2)
                for clf, (bv, bt) in base.items():
                    pure = _train(sx, sy, clf, sizes, seed)
                    mix = _train(np.r_[tx, sx], np.r_[ty, sy], clf, sizes, seed)
                    mt = _metrics(y[te], _predict(mix, x[te]))
                    mv = _metrics(y[va], _predict(mix, x[va]))
                    accept = mv["brier"] <= bv["brier"] and mv["auroc"] >= bv["auroc"] - 0.02
                    g = dict(common, classifier=clf, variant=variant, epsilon=eps, noise_seed=noise_seed,
                             synthetic_single_class=one)
                    rows.append(dict(g, arm="tstr", gate_choice="", single_class_fallback=one,
                                     **observed(_metrics(y[te], _predict(pure, x[te])))))
                    rows.append(dict(g, arm="augmentation", gate_choice="", single_class_fallback=False,
                                     **observed(mt)))
                    rows.append(dict(g, arm="validation_gated_augmentation",
                                     gate_choice="augmentation" if accept else "real_only_fallback",
                                     single_class_fallback=False, **observed(mt if accept else bt)))
    return rows


def masks_only(name):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    x, y, feats, _, _ = load(name)
    tr, _, te = split_indices(y)
    miss = (x == 0).astype(int)
    cols = np.flatnonzero(miss[tr].any(axis=0))
    out = dict(dataset=name, features_with_missing_in_train=len(cols), test_rows=len(te),
               test_pos=int(y[te].sum()))
    if len(cols) and len(np.unique(miss[tr][:, cols], axis=0)) > 1:
        lr = LogisticRegression(C=1, max_iter=2000, class_weight="balanced").fit(miss[tr][:, cols], y[tr])
        p = lr.predict_proba(miss[te][:, cols])[:, 1]
        out.update(masks_only_auroc=round(float(roc_auc_score(y[te], p)), 5),
                   masks_only_brier=round(float(brier_score_loss(y[te], p)), 5))
    rates = [(feats[j], miss[tr][y[tr] == 1, j].mean(), miss[tr][y[tr] == 0, j].mean()) for j in cols]
    if rates:
        top = max(rates, key=lambda r: abs(r[1] - r[2]))
        out.update(largest_gap_feature=top[0], missing_rate_pos=round(top[1], 4), missing_rate_neg=round(top[2], 4))
    return out


def check():
    for name in DATASETS:
        x, y, feats, sizes, stats = load(name)
        tr, va, te = split_indices(y)
        subs = subsets(y, tr)
        skipped = sorted({f for (s, f), c in subs.items() if c is None})
        print(f"\n== {name}: {stats}")
        print(f"   features={len(feats)}  positives={int(y.sum())}/{len(y)}  "
              f"train/val/test={len(tr)}/{len(va)}/{len(te)}  train positives={int(y[tr].sum())}")
        sizes10 = subs.get((SEEDS[0], 0.1))
        print(f"   10% subset size: {'skipped' if sizes10 is None else len(sizes10)}   skipped fractions: {skipped}")
        print(f"   masks-only check: {masks_only(name)}")
    print(f"\nClassifiers: {CLASSIFIER_IMPL}\nNoise: {NOISE_IMPL}")


def summarize(rows):
    fb = collections.defaultdict(lambda: [0, 0])
    brier = collections.defaultdict(list)
    for r in rows:
        if r["classifier"] != "LR":
            continue
        if r["arm"] == "tstr":
            fb[r["dataset"], r["variant"]][0] += bool(r["synthetic_single_class"])
            fb[r["dataset"], r["variant"]][1] += 1
        if r["fraction"] in (0.1, 0.25) and (r["arm"] == "real_only" or (r["arm"] == "tstr" and r["epsilon"] in (1.0, 4.0))):
            label = "real" if r["arm"] == "real_only" else f'{r["variant"]} eps{r["epsilon"]:g}'
            brier[r["dataset"], r["fraction"], label].append(r["brier"])
    print("\nSingle-class synthetic samples (LR rows = generator fits):")
    for (d, v), (k, n) in sorted(fb.items()):
        print(f"  {d:<16} {v}: {k}/{n}")
    print("\nMean LR synthesis-only Brier (and real-only), fractions 10% and 25%:")
    for key in sorted(brier):
        print(f"  {key[0]:<16} {key[1]:<5} {key[2]:<10} {np.mean(brier[key]):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--datasets", default=",".join(DATASETS))
    args = ap.parse_args()
    if args.check:
        check()
        return
    if not args.run:
        ap.error("use --check or --run")
    names = [n for n in args.datasets.split(",") if n]
    out = PAPERB / "results" / "run_level.csv"
    if out.exists():
        sys.exit(f"{out} already exists; move it aside before rerunning.")
    (PAPERB / "configs" / "bins_paperB.json").write_text(json.dumps(
        {n: dict(numeric=s["numeric"], categorical=s["categorical"], target=s["target"], exclude=s["exclude"],
                 source="Fixed before running from clinical reference ranges and broad physiological limits; "
                        "not computed from the data.") for n, s in DATASETS.items()}, indent=2), encoding="utf-8")
    start, rows, jobs = time.time(), [], [(n, s) for n in names for s in NOISE]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futures = {ex.submit(run_job, n, s): (n, s) for n, s in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            rows += fut.result()
            n, s = futures[fut]
            print(f"{i}/{len(jobs)} done: {n} noise {s}  ({time.time() - start:.0f}s)", flush=True)
    rows.sort(key=lambda r: tuple(str(r[k]) for k in ("dataset", "seed", "fraction", "classifier", "arm", "variant", "epsilon", "noise_seed")))
    with out.open("x", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    masks = [masks_only(n) for n in names]
    mpath = PAPERB / "results" / "masks_only.csv"
    with mpath.open("w", newline="", encoding="utf-8") as f:
        keys = sorted({k for m in masks for k in m})
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(masks)
    import sklearn
    log = dict(command=sys.argv, runtime_seconds=round(time.time() - start, 1), workers=args.workers,
               python=sys.version, numpy=np.__version__, sklearn=sklearn.__version__,
               classifier_impl=CLASSIFIER_IMPL, noise_impl=NOISE_IMPL, cpu=platform.processor(),
               split_seed=SPLIT_SEED, seeds=SEEDS, fractions=FRACTIONS, epsilons=EPSILONS, noise_seeds=NOISE,
               min_class_count=MIN_CLASS, dataset_stats={n: load(n)[4] for n in names},
               raw_sha256={n: sha256(RAW / DATASETS[n]["file"]) for n in names},
               outputs={str(out): sha256(out), str(mpath): sha256(mpath)})
    (PAPERB / "logs" / "run_paperB.json").write_text(json.dumps(log, indent=2), encoding="utf-8")
    summarize(rows)
    print(f"\nWrote {out} ({len(rows)} rows), {mpath}, logs/run_paperB.json")


if __name__ == "__main__":
    main()
