"""Verify the returned Colab ZIP, replay the 10% classifiers, then render."""
import argparse
import csv
from hashlib import sha256
import io
import itertools
import json
from pathlib import Path
from statistics import mean
import zipfile

from run_mst_aim_colab import (
    ARMS, EPSILONS, FRACTIONS, METHODS, MODELS, NOISE, REVISION, ROOT, SEEDS, SMOKE,
    all_specs, atomic_bytes, atomic_json, calculate, csv_content, csv_rows, data_identity,
    decode_sample, digest, key, load_study, read_json, sample_name, source_digest, verify_classifier_environment,
)

PAPER = ROOT.parent
VARIANTS = ("A", "B", "C", *METHODS)
PLAN = set(all_specs())


def read_table(archive, name):
    return list(csv.DictReader(io.StringIO(archive.read("results/" + name).decode())))


def index(rows, identify):
    out = {identify(row): row for row in rows}
    if len(out) != len(rows):
        raise ValueError("Duplicate result key")
    return out


def metric_key(row):
    return (*key(row), row["classifier"], row["arm"])


def verify_archive(archive):
    names = archive.namelist()
    path = "results/SHA256.json"
    if len(names) != len(set(names)) or path not in names:
        raise ValueError("Missing checksum manifest or duplicate ZIP entries")
    checksums = json.loads(archive.read(path))
    if set(names) != {path, *("results/" + n for n in checksums)}:
        raise ValueError("ZIP roster does not match its checksum manifest")
    for name, expected in checksums.items():
        if name.startswith("/") or "\\" in name or any(part in ("", ".", "..") for part in name.split("/")):
            raise ValueError(f"Unexpected ZIP path: {name}")
        if sha256(archive.read("results/" + name)).hexdigest() != expected:
            raise ValueError(f"Returned SHA-256 differs: {name}")
    run = json.loads(archive.read("results/run.json"))
    env = run["environment"]
    trusted = read_json(ROOT / "data/SHA256_MANIFEST.json")
    if (env["runner_sha256"] != source_digest(ROOT / "run_mst_aim_colab.py")
            or env["input_sha256"] != data_identity()
            or env["private_pgm_revision"] != REVISION
            or env["mechanisms_sha256"] != trusted["private_pgm_source_sha256"]
            or env["accelerator"] != "cpu"):
        raise ValueError("Returned inputs, code revision or platform differ")
    smoke = json.loads(archive.read("results/smoke.json"))
    if smoke["status"] != "PASS" or smoke["environment"] != env:
        raise ValueError("Missing matching smoke PASS")
    smoke_records = index(smoke['results'], lambda entry: key(entry['manifest']))
    if set(smoke_records) != set(SMOKE):
        raise ValueError('Unexpected smoke roster')
    for spec, entry in smoke_records.items():
        row = entry['manifest']
        if (row['generation_failure'] or row['path'] != sample_name(spec)
                or row['sha256'] != checksums.get('smoke_evidence/' + row['path'])
                or len(entry['scores']) != 4 or any(r['status'] != 'OK' for r in entry['scores'])):
            raise ValueError(f'Invalid smoke artifact: {spec}')
    manifests = index(read_table(archive, 'synthetic_manifest.csv'), key)
    scores = index(read_table(archive, "baselines_mst_aim.csv"), metric_key)
    expected_scores = {(*spec, model, arm) for spec in PLAN for model, arm in itertools.product(MODELS, ARMS)}
    if set(manifests) != PLAN or set(scores) != expected_scores:
        raise ValueError("Incomplete condition grid")
    complete = json.loads(archive.read("results/completion.json"))
    if (complete["conditions"] != len(manifests) or complete["score_rows"] != len(scores)
            or complete["generation_failures"] != sum(r["generation_failure"] == "True" for r in manifests.values())
            or complete["failed_scores"] != sum(r["status"] != "OK" for r in scores.values())):
        raise ValueError("Completion summary differs")
    expected_samples = set()
    for spec, row in manifests.items():
        relative = sample_name(spec)
        checkpoint = "conditions/" + relative.removeprefix("synthetic/").replace(".csv", ".json")
        recorded = json.loads(archive.read("results/" + checkpoint))
        if {k: str(v) for k, v in recorded["manifest"].items()} != row:
            raise ValueError(f"Manifest differs from checkpoint: {spec}")
        all_rows = index([dict(recorded["manifest"], **item) for item in recorded["scores"]], metric_key)
        if set(all_rows) != {(*spec, model, arm) for model, arm in itertools.product(MODELS, ARMS)}:
            raise ValueError(f"Invalid scored checkpoint: {spec}")
        if row["generation_failure"] == "False":
            expected_samples.add(relative)
            if row["path"] != relative or row["sha256"] != checksums.get(relative):
                raise ValueError(f"Synthetic manifest differs: {spec}")
        elif row["generation_failure"] != "True" or row["path"] or row["sha256"] or not row["generation_error"]:
            raise ValueError(f"Invalid failure row: {spec}")
        for score_id, value in all_rows.items():
            candidate = scores[score_id]
            if {k: str(v) for k, v in value.items()} != candidate:
                raise ValueError(f"Score differs from checkpoint: {score_id}")
            if row["generation_failure"] == "True" and candidate["status"] != "FAIL":
                raise ValueError(f"Scored a failed generation: {score_id}")
            if candidate["status"] == "OK":
                if any(not 0 <= float(candidate[metric]) <= 1 for metric in ("brier", "auroc")):
                    raise ValueError(f"Invalid metric: {score_id}")
            elif (candidate["status"] != "FAIL" or candidate["brier"] or candidate["auroc"]
                  or not candidate["error"]):
                raise ValueError(f"Invalid score failure: {score_id}")
    if expected_samples != {n for n in checksums if n.startswith("synthetic/")}:
        raise ValueError("Unexpected synthetic sample roster")
    return manifests, scores, env


def replay(archive, records, scores, expected):
    mismatches = []
    checked = 0
    with verify_classifier_environment(expected):
        study = load_study()
        for spec, row in sorted(records.items()):
            _, seed, fraction, _, _ = spec
            if fraction != 0.1 or row["generation_failure"] == "True":
                continue
            expected_count = len(study[5][seed, fraction])
            if int(row["train_rows"]) != expected_count or int(row["test_rows"]) != len(study[4]):
                raise ValueError(f"Unexpected sample/roster count: {spec}")
            sample = decode_sample(archive.read("results/" + row["path"]), expected_count, study[2], study[3])
            for score in calculate(sample, study, seed, fraction):
                identifier = (*spec, score["classifier"], score["arm"])
                earlier = scores[identifier]
                checked += 1
                for field in ("brier", "auroc", "synthetic_single_class", "single_class_fallback"):
                    if str(score[field]) != earlier[field]:
                        mismatches.append(dict(key=identifier, field=field, colab=earlier[field], local=score[field]))
    if checked == 0:
        raise ValueError("No successful smallest-subset replay cases")
    return checked, mismatches


def dataset_means(rows, table, seed_key, draw_key, expected_methods):
    index(rows, lambda r: (r["method"], seed_key(r), float(r["fraction"]), float(r["epsilon"]),
                           r["classifier"], r["arm"], draw_key(r)))
    for r in rows:
        if r["method"] not in expected_methods:
            raise ValueError("Unexpected benchmark method")
        group = (r["method"], float(r["fraction"]), float(r["epsilon"]), r["classifier"], r["arm"])
        if r.get("status", "OK") == "OK":
            table.setdefault(group, {}).setdefault(seed_key(r), []).append(float(r["brier"]))


def render(score_rows, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    existing = [dict(r, method=r["variant"]) for r in csv_rows(PAPER / "results/allocation_replicated.csv")
                if r["arm"] in ARMS]
    real = [r for r in csv_rows(PAPER / "results/baseline_run_level.csv") if r["arm"] == "real_only"]
    controls = index(real, lambda r: (float(r["fraction"]), r["classifier"], int(r["seed"])))
    if set(controls) != set(itertools.product(FRACTIONS, MODELS, SEEDS)):
        raise ValueError("Missing matched real-only results")
    table = {}
    dataset_means(existing, table, lambda r: int(r["seed"]), lambda r: int(r["noise_seed"]), ("A", "B", "C"))
    dataset_means(score_rows, table, lambda r: int(r["seed"]), lambda r: int(r["noise_seed"]), METHODS)
    random = np.random.default_rng(2026)
    draws = random.integers(0, len(SEEDS), (10000, len(SEEDS)))

    def summarize(values):
        if set(values) != set(SEEDS):
            return (None, None, None)
        v = np.array([values[k] for k in SEEDS])
        lo, hi = np.quantile(v[draws].mean(axis=1), (.025, .975))
        return float(v.mean()), float(lo), float(hi)

    def complete(method, fraction, epsilon, model, arm):
        group = table.get((method, fraction, epsilon, model, arm), {})
        return {seed: mean(values) for seed, values in group.items() if len(values) == len(NOISE)}

    summaries, contrasts = [], []
    for fraction, epsilon, model, arm in itertools.product(FRACTIONS, EPSILONS, MODELS, ARMS):
        control = {s: float(controls[fraction, model, s]["brier"]) for s in SEEDS}
        means = {name: complete(name, fraction, epsilon, model, arm) for name in VARIANTS}
        means["Real only"] = control
        for name, values in means.items():
            estimate, lo, hi = summarize(values)
            summaries.append(dict(method=name, fraction=fraction, epsilon=epsilon, classifier=model,
                                  arm=arm, complete_seeds=len(values), mean_brier=estimate, lo=lo, hi=hi))
        for left, right in [*itertools.product(("B", "C"), METHODS), *((m, "Real only") for m in METHODS)]:
            estimates = {s: means[left][s] - means[right][s] for s in means[left].keys() & means[right].keys()}
            estimate, lo, hi = summarize(estimates)
            direction = ("incomplete" if lo is None else "lower" if hi < 0 else "higher" if lo > 0 else "inconclusive")
            contrasts.append(dict(method=left, comparator=right, fraction=fraction, epsilon=epsilon,
                                  classifier=model, arm=arm, paired_seed_count=len(estimates),
                                  difference=estimate, lo=lo, hi=hi, direction=direction))
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_bytes(output_dir / "baselines_summary.csv", csv_content(summaries))
    atomic_bytes(output_dir / "baselines_paired.csv", csv_content(contrasts))
    summary = {(r["method"], r["fraction"], r["epsilon"], r["classifier"], r["arm"]): r for r in summaries}

    lines = [r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{Mean Brier scores by training fraction, classifier, and arm. "
             r"A/B/C are histogram allocations. C uses unnoised class counts. "
             r"MST/AIM use approximate privacy parameters. Missing cells lack ten successful draws for each data seed.}",
             r"\begin{tabular}{llrr|rrrrrr}", r"\toprule",
             r"Model & Arm & Fraction & $\epsilon$ & Real only & A & B & C & MST & AIM \\", r"\midrule"]
    for model, arm, fraction, epsilon in itertools.product(MODELS, ARMS, FRACTIONS, (1.0, 4.0)):
        values = []
        for name in ("Real only", *VARIANTS):
            cell = summary[name, fraction, epsilon, model, arm]
            values.append("--" if cell["mean_brier"] is None else f"{cell['mean_brier']:.4f}")
        label = "Synthesis" if arm == "tstr" else "Augmentation"
        lines.append(f"{model} & {label} & {fraction:.0%}".replace("%", r"\%") +
                     f" & {epsilon:g} & " + " & ".join(values) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    atomic_bytes(output_dir / "baselines.tex", ("\n".join(lines) + "\n").encode())

    plt.rcParams.update({"font.size": 9})
    styles = [("#0072B2", "o", "-"), ("#D55E00", "s", "--"), ("#009E73", "^", "-."),
              ("#5C3F91", "D", ":"), ("#444444", "v", (0, (3, 1, 1, 1)))]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5), sharex=True, sharey=True, layout="constrained")
    for fraction, ax in zip(FRACTIONS, axes.flat, strict=True):
        for name, (color, marker, style) in zip(VARIANTS, styles, strict=True):
            points = [summary[name, fraction, eps, "LR", "tstr"] for eps in EPSILONS]
            ax.plot(EPSILONS, [p["mean_brier"] if p["mean_brier"] is not None else np.nan for p in points],
                    color=color, marker=marker, linestyle=style, label=name)
            limits = [[p[field] if p[field] is not None else np.nan for p in points] for field in ("lo", "hi")]
            ax.fill_between(EPSILONS, *limits, color=color, alpha=0.1)
        ax.set_title(f"{fraction:.0%} of training rows")
        ax.set_xscale("log", base=2)
        ax.set_xticks(EPSILONS, labels=[f"{e:g}" for e in EPSILONS])
        ax.grid(alpha=0.2)
    axes[0, 0].legend(ncols=2)
    fig.supxlabel("Replacement-equivalent per-fit epsilon")
    fig.supylabel("Synthesis-only Brier score (LR)")
    memory = io.BytesIO()
    fig.savefig(memory, dpi=220, format="png")
    atomic_bytes(output_dir / "allocation_brier_replicated.png", memory.getvalue())
    plt.close(fig)
    return contrasts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "returned/results.zip")
    args = parser.parse_args()
    if not args.archive.is_file():
        raise FileNotFoundError(args.archive)
    with zipfile.ZipFile(args.archive) as archive:
        manifests, scores, environment = verify_archive(archive)
        verified, differences = replay(archive, manifests, scores, environment["packages"])
        report = dict(status="FAIL" if differences else "PASS", archive_sha256=digest(args.archive),
                      generated=sum(r["generation_failure"] == "False" for r in manifests.values()),
                      failed=sum(r["generation_failure"] == "True" for r in manifests.values()),
                      replayed_rows=verified, mismatches=differences)
        atomic_json(PAPER / "logs/colab_mst_aim_verification.json", report)
        if differences:
            raise ValueError(f"Exact smallest-subset replay failed at {len(differences)} field(s)")
        outputs = ROOT / "returned/verified"
        contrasts = render(list(scores.values()), outputs)
        rendered = {
            outputs / "baselines_summary.csv": PAPER / "results/baselines_summary.csv",
            outputs / "baselines_paired.csv": PAPER / "results/baselines_paired.csv",
            outputs / "baselines.tex": PAPER / "tables/baselines.tex",
            outputs / "allocation_brier_replicated.png": PAPER / "figures/allocation_brier_replicated.png",
        }
        for source, target in rendered.items():
            atomic_bytes(target, source.read_bytes())
        for name in ("baselines_mst_aim.csv", "synthetic_manifest.csv"):
            atomic_bytes(PAPER / "results" / name, archive.read("results/" + name))
        report["primary_10_and_25_percent"] = [
            r for r in contrasts if r["fraction"] in (.1, .25) and r["epsilon"] in (1., 4.)
            and r["classifier"] == "LR" and r["arm"] == "tstr" and r["method"] in ("B", "C")
        ]
        report["output_sha256"] = {
            p.relative_to(PAPER).as_posix(): digest(p)
            for p in (*rendered.values(), PAPER / "results/baselines_mst_aim.csv", PAPER / "results/synthetic_manifest.csv")
        }
        atomic_json(PAPER / "logs/colab_mst_aim_verification.json", report)
        print(f"PASS: {verified} 10% classifier/arm rows reproduced exactly; tables and figure generated")


if __name__ == "__main__":
    main()
