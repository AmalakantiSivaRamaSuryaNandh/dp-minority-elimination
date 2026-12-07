"""Paper 4 CPU generator and classifier replay. Launch with Python 3.12."""
import argparse
import contextlib
import csv
from hashlib import file_digest, sha256
import importlib.metadata as metadata
import io
import itertools
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
from time import perf_counter
import zipfile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REVISION = "ca1f2869a563217f891fea65a2c5261697cebbcb"
METHODS = ("MST", "AIM")
SEEDS = (11, 23, 37, 53, 71)
FRACTIONS = (1.0, 0.5, 0.25, 0.1)
EPSILONS = (0.5, 1.0, 2.0, 4.0, 8.0)
NOISE = tuple(range(1001, 1011))
MODELS = ("LR", "RF")
ARMS = ("tstr", "augmentation")
SMOKE = [(m, 11, 0.1, 1.0, 1001) for m in METHODS]
DATA_FILES = {"ckd.csv", "locked_splits.csv", "training_subset_membership.csv", "bins.json", "protocol.json"}


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_digest(path):
    return sha256(path.read_bytes().replace(bytes((13, 10)), bytes((10,)))).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def csv_content(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode()


def atomic_bytes(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_bytes(payload)
    temporary.replace(path)


def atomic_json(path, data):
    atomic_bytes(path, (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n").encode())


def data_identity():
    manifest = read_json(DATA / "SHA256_MANIFEST.json")
    records = manifest["archive_inputs"]
    if set(records) != DATA_FILES:
        raise ValueError("Unexpected input manifest roster")
    for name, expected in records.items():
        if digest(DATA / name) != expected:
            raise ValueError(f"Input hash differs: {name}")
    return records


def clean(value):
    value = str(value).strip().lower().replace("\t", "")
    return "" if value in ("", "nan", "?", "none") else value


def load_study():
    import numpy as np

    data_identity()
    protocol = read_json(DATA / "protocol.json")
    for field, values in (("training_seeds", SEEDS), ("scarcity_fractions", FRACTIONS),
                          ("epsilons", EPSILONS)):
        if tuple(protocol[field]) != values:
            raise ValueError(f"Unexpected protocol {field}")
    config = read_json(DATA / "bins.json")
    numeric, categorical = config["numeric"], config["categorical"]
    rows = csv_rows(DATA / "ckd.csv")
    names = [name for name in rows[0] if name != "class"]
    if len(names) != 24 or set(names) != set(numeric) | set(categorical):
        raise ValueError("Unexpected CKD columns")
    sizes = [len(numeric[name]) if name in numeric else len(categorical[name]) + 2 for name in names]
    encoded, labels, source_rows, profiles = [], [], [], {}
    for source, row in enumerate(rows):
        label = {"ckd": 1, "notckd": 0}[clean(row["class"])]
        profile = tuple(clean(row[name]) for name in names)
        if profile in profiles:
            if profiles[profile] != label:
                raise ValueError("Duplicate feature profile with conflicting label")
            continue
        profiles[profile] = label
        codes = []
        for name, raw in zip(names, profile, strict=True):
            if not raw:
                codes.append(0)
            elif name in numeric:
                value = float(raw)
                edges = numeric[name]
                codes.append(0 if not np.isfinite(value) else
                             1 + int(np.searchsorted(edges[1:-1], np.clip(value, edges[0], edges[-1]), side="right")))
            else:
                value = format(float(raw), "g") if name in ("sg", "al", "su") else raw
                choices = categorical[name]
                codes.append(1 + choices.index(value) if value in choices else len(choices) + 1)
        encoded.append(codes)
        labels.append(label)
        source_rows.append(source)
    lookup = {source: i for i, source in enumerate(source_rows)}
    x, y = np.asarray(encoded, dtype=int), np.asarray(labels, dtype=int)
    split = csv_rows(DATA / "locked_splits.csv")
    if len(split) != len(source_rows) or {int(r["source_row"]) for r in split} != set(lookup):
        raise ValueError("Locked row roster mismatch")
    if any(y[lookup[int(r["source_row"])]] != int(r["target"]) for r in split):
        raise ValueError("Locked labels mismatch")
    train, validation, test = [
        np.array([lookup[int(r["source_row"])] for r in split if r["split"] == kind])
        for kind in ("train", "validation", "test")
    ]
    if tuple(map(len, (train, validation, test))) != (240, 80, 80):
        raise ValueError("Unexpected train/validation/test counts")
    membership = {}
    for row in csv_rows(DATA / "training_subset_membership.csv"):
        key = int(row["seed"]), float(row["fraction"])
        membership.setdefault(key, []).append(int(row["source_row"]))
    if set(membership) != set(itertools.product(SEEDS, FRACTIONS)):
        raise ValueError("Locked subset roster mismatch")
    subsets = {}
    for (seed, fraction), selected in membership.items():
        # Preserve saved order. Recheck membership and stratified counts.
        ix = np.array([lookup[source] for source in selected])
        if len(set(ix)) != len(ix) or not set(ix) <= set(train):
            raise ValueError(f"Invalid training membership for {(seed, fraction)}")
        for count, available in zip(np.bincount(y[ix], minlength=2),
                                    np.bincount(y[train], minlength=2), strict=True):
            if count != max(2, round(int(available) * fraction)):
                raise ValueError(f"Invalid class count in {(seed, fraction)}")
        subsets[seed, fraction] = ix
    return x, y, names, sizes, test, subsets


def validate_sample(sample, expected, sizes):
    import numpy as np

    if sample.shape != (expected, len(sizes) + 1) or not np.issubdtype(sample.dtype, np.integer):
        raise ValueError("Synthetic shape or dtype mismatch")
    if (sample < 0).any() or (sample >= np.asarray([*sizes, 2])).any():
        raise ValueError("Synthetic data is outside the public fixed domain")
    return sample


def sample_csv(sample, names):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow([*names, "class"])
    writer.writerows(sample.tolist())
    return stream.getvalue().encode()


def decode_sample(payload, expected, names, sizes):
    import numpy as np

    reader = csv.reader(io.StringIO(payload.decode("utf-8"), newline=""))
    if next(reader, None) != [*names, "class"]:
        raise ValueError("Synthetic CSV columns differ")
    return validate_sample(np.array([[int(value) for value in row] for row in reader]), expected, sizes)


def calculate(sample, study, seed, fraction):
    import numpy as np
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import brier_score_loss, roc_auc_score
    from sklearn.preprocessing import OneHotEncoder

    x, y, _, sizes, test, subsets = study
    ix = subsets[seed, fraction]
    sx, sy = sample[:, :-1], sample[:, -1]
    single = len(np.unique(sy)) < 2
    for model, arm in itertools.product(MODELS, ARMS):
        tx, ty = (sx, sy) if arm == "tstr" else (np.r_[x[ix], sx], np.r_[y[ix], sy])
        enc = OneHotEncoder(categories=[np.arange(k) for k in sizes], sparse_output=False, handle_unknown="error")
        if single and arm == "tstr":
            classifier = DummyClassifier(strategy="prior")
        elif model == "LR":
            classifier = LogisticRegression(C=1, max_iter=2000, class_weight="balanced", random_state=seed)
        else:
            classifier = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced",
                                                n_jobs=1, random_state=seed)
        classifier.fit(enc.fit_transform(tx), ty)
        probs = classifier.predict_proba(enc.transform(x[test]))
        pos = probs[:, list(classifier.classes_).index(1)] if 1 in classifier.classes_ else np.zeros(len(test))
        yield dict(classifier=model, arm=arm, status="OK", error="", synthetic_single_class=single,
                   single_class_fallback=single and arm == "tstr",
                   brier=float(brier_score_loss(y[test], pos)), auroc=float(roc_auc_score(y[test], pos)))


def draw(method, subset, domain, epsilon, delta, noise, sampling, *, progress=False):
    import aim
    import mst
    from mbi import Dataset, estimation
    import numpy as np

    def report(step):
        if progress:
            print(f'Smoke {method}: {step}', file=sys.stderr, flush=True)

    attributes = tuple(domain)
    data = Dataset(dict(zip(attributes, subset.T, strict=True)), domain)
    np.random.seed(noise)
    count = len(subset)
    if method == "AIM":
        workload = [(pair, 1.0) for pair in itertools.combinations(attributes, 2)]
        report('estimating AIM marginals')
        model, _ = aim.AIM(epsilon, delta, prng=np.random.RandomState(noise)).run(
            data, workload, num_synth_rows=count)
        report('sampling the fitted model')
        np.random.seed(sampling)
        sample = model.synthetic_data(rows=count)
    else:
        rho = mst.cdp_rho(epsilon, delta)
        sigma = math.sqrt(3 / (2 * rho))
        report('measuring single-feature marginals')
        one_way = mst.measure(data, [(name,) for name in domain], sigma)
        compressed, one_way, undo = mst.compress_domain(data, one_way)
        report('selecting MST marginals')
        queries = mst.select(compressed, rho / 3, one_way)
        two_way = mst.measure(compressed, queries, sigma)
        report('estimating the MST model')
        model = estimation.MirrorDescent().estimate(compressed.domain, one_way + two_way, iters=10000)
        report('sampling the fitted model')
        np.random.seed(sampling)
        sample = undo(model.synthetic_data(rows=count))
    values = sample.to_dict()
    return np.column_stack([values[name] for name in attributes])


def all_specs():
    return itertools.product(METHODS, SEEDS, FRACTIONS, EPSILONS, NOISE)


def sample_name(spec):
    method, seed, fraction, epsilon, noise_seed = spec
    return f"synthetic/{method}/{seed}_{fraction:g}_{epsilon:g}_{noise_seed}.csv"


def condition_path(root, spec):
    return root / "conditions" / Path(sample_name(spec)).with_suffix(".json").relative_to("synthetic")


def failure_scores(reason):
    return [dict(classifier=model, arm=arm, status="FAIL", error=reason, synthetic_single_class="",
                 single_class_fallback="", brier="", auroc="")
            for model, arm in itertools.product(MODELS, ARMS)]


def run_condition(spec, study, domain, root, *, progress=False):
    import numpy as np

    method, seed, fraction, epsilon, noise_seed = spec
    x, y, names, sizes, test, subsets = study
    ix = subsets[seed, fraction]
    state = np.random.SeedSequence((noise_seed, seed, FRACTIONS.index(fraction), EPSILONS.index(epsilon),
                                    METHODS.index(method))).generate_state(2).tolist()
    delta = 1e-9 / (1 + math.exp(epsilon / 2))
    relative = sample_name(spec)
    destination = root / relative
    started = perf_counter()
    manifest = dict(method=method, seed=seed, fraction=fraction, epsilon=epsilon, noise_seed=noise_seed,
                    noise_state=state[0], sample_state=state[1], add_remove_epsilon=epsilon / 2,
                    add_remove_delta=delta, replacement_delta=1e-9, train_rows=len(ix), test_rows=len(test),
                    generation_failure=False, generation_error="", path="", sha256="")
    try:
        if not destination.is_file():
            with contextlib.redirect_stdout(io.StringIO()):
                sample = validate_sample(draw(method, np.column_stack((x[ix], y[ix])), domain,
                                              epsilon / 2, delta, *state, progress=progress), len(ix), sizes)
            atomic_bytes(destination, sample_csv(sample, names))
        raw = destination.read_bytes()
        sample = decode_sample(raw, len(ix), names, sizes)
        manifest.update(path=relative, sha256=sha256(raw).hexdigest())
    except OSError:
        raise
    except Exception as error:
        if destination.exists():
            raise
        reason = f"{type(error).__name__}: {error}"
        manifest.update(generation_failure=True, generation_error=reason)
        scores = failure_scores(reason)
    else:
        try:
            scores = list(calculate(sample, study, seed, fraction))
        except Exception as error:
            scores = failure_scores(f"{type(error).__name__}: {error}")
    manifest["runtime_seconds"] = perf_counter() - started
    return dict(manifest=manifest, scores=scores)


def key(row):
    return (row["method"], int(row["seed"]), float(row["fraction"]),
            float(row["epsilon"]), int(row["noise_seed"]))


def environment(private_pgm):
    import jax
    import sklearn

    expected = ["jax", "jaxlib", "mbi", "numpy", "pandas", "scipy", "scikit-learn"]
    packages = {name: metadata.version(name) for name in expected}
    if packages["mbi"] != "2.1.0" or sklearn.__version__ != "1.6.1" or jax.default_backend() != "cpu":
        raise ValueError("Wrong MBI, classifier version, or accelerator")
    repo = private_pgm.resolve()
    run = lambda *args: subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()
    if run("rev-parse", "HEAD") != REVISION or run("status", "--porcelain"):
        raise ValueError("Private-PGM checkout differs from the pinned clean commit")
    installed = json.loads(metadata.distribution("mbi").read_text("direct_url.json"))
    if installed.get("vcs_info", {}).get("commit_id") != REVISION:
        raise ValueError("Installed MBI revision differs from the required commit")
    mechanism_hashes = {name: source_digest(repo / 'mechanisms' / name) for name in ('mst.py', 'aim.py')}
    if mechanism_hashes != read_json(DATA / 'SHA256_MANIFEST.json')['private_pgm_source_sha256']:
        raise ValueError('Private-PGM mechanism source differs from the package manifest')
    sys.path.insert(0, str(repo / 'mechanisms'))
    return dict(private_pgm_revision=REVISION, packages=packages,
                mechanisms_sha256=mechanism_hashes,
                runner_sha256=source_digest(Path(__file__)), input_sha256=data_identity(),
                python=sys.version, cpu=platform.processor() or platform.machine(), accelerator="cpu",
                pip_freeze=subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True).splitlines())


def verify_classifier_environment(expected=None):
    import sklearn
    from threadpoolctl import threadpool_limits

    if sklearn.__version__ != "1.6.1":
        raise ValueError("Exact replay requires scikit-learn 1.6.1")
    if expected:
        for name in ("numpy", "scipy", "scikit-learn"):
            if metadata.version(name) != expected[name]:
                raise ValueError(f"Exact replay requires {name}=={expected[name]}")
    return threadpool_limits(limits=1)


def pack(root, destination):
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.name != "SHA256.json")
    if any(p.suffix == ".partial" for p in paths):
        raise ValueError("Incomplete file in run directory")
    hashes = {p.relative_to(root).as_posix(): digest(p) for p in paths}
    atomic_json(root / "SHA256.json", hashes)
    with zipfile.ZipFile(destination, "x", zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(hashes):
            archive.write(root / name, "results/" + name)
        archive.write(root / "SHA256.json", "results/SHA256.json")


def run(args):
    from mbi import Domain

    # The pinned MST helpers still use the old name on every Domain instance,
    # including domains created during compression and decompression.
    if not hasattr(Domain, 'attrs'):
        Domain.attrs = property(lambda self: self.attributes)

    root = args.output.resolve()
    if args.mode == "smoke":
        if root.exists():
            raise FileExistsError(root)
        root.mkdir(parents=True)
    if args.mode == 'smoke':
        print('Smoke: verifying environment and locked inputs', flush=True)
    meta = environment(args.private_pgm)
    study = load_study()
    domain = Domain([*study[2], "class"], [*study[3], 2])
    if args.mode == "smoke":
        results = []
        for spec in SMOKE:
            print(f'Smoke starting {spec}', flush=True)
            result = run_condition(spec, study, domain, root, progress=True)
            atomic_json(root / f'smoke_{spec[0]}.json', result)
            record = result["manifest"]
            if record["generation_failure"] or any(r["status"] != "OK" for r in result["scores"]):
                atomic_json(root / "smoke_failure.json", result)
                reasons = sorted({r['error'] for r in result['scores'] if r['error']})
                raise ValueError(f'Method smoke failed for {spec}: ' + '; '.join(reasons))
            payload = (root / record["path"]).read_bytes()
            if sha256(payload).hexdigest() != record["sha256"]:
                raise ValueError("Smoke synthetic hash mismatch")
            sample = decode_sample(payload, record["train_rows"], study[2], study[3])
            if list(calculate(sample, study, spec[1], spec[2])) != result["scores"]:
                raise ValueError(f"Smoke classifier replay differs for {spec}")
            results.append(result)
            print(f'Smoke {spec[0]}: generation and classifier replay passed', flush=True)
        atomic_json(root / "smoke.json", dict(status="PASS", environment=meta, results=results))
        print("PASS: both 10% smoke fits and their saved-file replay")
        return

    smoke = read_json(args.smoke / "smoke.json")
    if smoke["status"] != "PASS" or smoke["environment"] != meta:
        raise ValueError("Smoke did not pass in this package and environment")
    manifest_path = root / "run.json"
    if not manifest_path.is_file():
        atomic_json(manifest_path, dict(environment=meta, command=sys.argv))
        atomic_json(root / "smoke.json", smoke)
    elif read_json(manifest_path)["environment"] != meta:
        raise ValueError("Resume environment or input hashes differ")
    elif not (root / "smoke.json").is_file():
        atomic_json(root / "smoke.json", smoke)
    for entry in smoke['results']:
        record = entry['manifest']
        payload = (args.smoke / record['path']).read_bytes()
        if sha256(payload).hexdigest() != record['sha256']:
            raise ValueError('Smoke evidence hash differs')
        evidence = root / 'smoke_evidence' / record['path']
        if not evidence.exists():
            atomic_bytes(evidence, payload)
        elif digest(evidence) != record['sha256']:
            raise ValueError('Copied smoke evidence hash differs')
    started = perf_counter()
    finished = 0
    for spec in all_specs():
        checkpoint = condition_path(root, spec)
        if checkpoint.exists():
            continue
        result = run_condition(spec, study, domain, root)
        atomic_json(checkpoint, result)
        finished += 1
        print(spec, "FAIL" if result["manifest"]["generation_failure"] else "generated",
              f"{result['manifest']['runtime_seconds']:.2f}s", flush=True)
        if args.limit and finished >= args.limit:
            print("Chunk saved. Run again to continue.")
            break
    spec_list = list(all_specs())
    if not all(condition_path(root, spec).is_file() for spec in spec_list):
        return
    manifests, scores = [], []
    for spec in spec_list:
        result = read_json(condition_path(root, spec))
        record = result["manifest"]
        if key(record) != spec or len(result["scores"]) != 4:
            raise ValueError(f"Bad condition checkpoint: {spec}")
        if not record["generation_failure"] and digest(root / record["path"]) != record["sha256"]:
            raise ValueError(f"Changed synthetic output: {spec}")
        manifests.append(record)
        scores.extend(dict(record, **score) for score in result["scores"])
    atomic_bytes(root / "synthetic_manifest.csv", csv_content(manifests))
    atomic_bytes(root / "baselines_mst_aim.csv", csv_content(scores))
    atomic_json(root / "completion.json", dict(conditions=len(manifests), score_rows=len(scores),
                                              generation_failures=sum(r["generation_failure"] for r in manifests),
                                              failed_scores=sum(r["status"] != "OK" for r in scores),
                                              condition_runtime_seconds=sum(r["runtime_seconds"] for r in manifests),
                                              finishing_session_seconds=perf_counter() - started))
    pack(root, args.zip.resolve())
    print(f"Packaged {len(manifests)} conditions and {len(scores)} model/arm rows in {args.zip}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "run"))
    parser.add_argument("--private-pgm", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", type=Path)
    parser.add_argument("--zip", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="Maximum new conditions in this session; zero runs all.")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0" or os.environ.get("JAX_PLATFORMS") != "cpu":
        parser.error("Use PYTHONHASHSEED=0 and JAX_PLATFORMS=cpu")
    if args.limit < 0 or (args.mode == "run" and (args.smoke is None or args.zip is None)):
        parser.error("Run requires --smoke and --zip, with a nonnegative --limit")
    if args.mode == "run" and (args.zip.resolve().is_relative_to(args.output.resolve()) or args.zip.exists()):
        parser.error("Choose an unused --zip path outside the run directory")
    if args.mode == "smoke":
        # Also use GNU timeout in the notebook to cover native calls and imports.
        signal.signal(signal.SIGALRM, lambda *_: sys.exit("FAIL: 120-second smoke time limit"))
        signal.alarm(120)
    with verify_classifier_environment():
        run(args)
    if args.mode == "smoke":
        signal.alarm(0)


if __name__ == "__main__":
    main()
