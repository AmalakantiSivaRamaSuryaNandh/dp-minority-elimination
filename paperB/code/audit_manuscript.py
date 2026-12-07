"""Completeness audit for the Paper B manuscript package."""
import hashlib, re
from pathlib import Path
import matplotlib.image as mpimg

P = Path(__file__).resolve().parents[1]
tex = (P / "manuscript" / "paperB.tex").read_text(encoding="utf-8")
out = []
say = out.append
ok = lambda b: "OK " if b else "XX "

inputs = re.findall(r"\\input\{([^}]+)\}", tex)
graphics = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
value_files = [i for i in inputs if Path(i).name.startswith("values")]
table_files = [i for i in inputs if i not in value_files]
body = tex + "".join("\n" + (P / t).read_text(encoding="utf-8") for t in table_files if (P / t).exists())

say("=== 1. FIGURES ===")
for g in graphics:
    f = P / g
    dims = mpimg.imread(f).shape[:2] if f.exists() else None
    say(f"  {ok(f.exists() and (P / 'overleaf' / g).exists())}{g}   {'%dx%d px' % (dims[1], dims[0]) if dims else 'MISSING'}")
for f in sorted((P / "figures").glob("*.png")):
    if f"figures/{f.name}" not in graphics:
        say(f"  -- not used in paper: figures/{f.name}")

say("\n=== 2. TABLES ===")
for t in table_files:
    say(f"  {ok((P / t).exists() and (P / 'overleaf' / t).exists())}{t}")
for f in sorted((P / "tables").glob("table_*.tex")) + sorted((P / "tables").glob("missing*.tex")):
    if f"tables/{f.name}" not in table_files:
        say(f"  -- not used in paper: tables/{f.name}")

say("\n=== 3. CROSS-REFERENCES ===")
labels = set(re.findall(r"\\label\{([^}]+)\}", body)); refs = set(re.findall(r"\\ref\{([^}]+)\}", body))
say(f"  {ok(not (refs - labels))}undefined references: {sorted(refs - labels) or 'none'}")
say(f"  -- labels never referenced: {sorted(labels - refs) or 'none'}")

say("\n=== 4. CITATIONS ===")
cites = {k.strip() for g in re.findall(r"\\cite\{([^}]+)\}", tex) for k in g.split(",")}
bibf = P / "manuscript" / "references.bib"; bib = set(re.findall(r"\\bibitem\{([^}]+)\}", tex)) | (set(re.findall(r"@\w+\{([^,\s]+),", bibf.read_text(encoding="utf-8"))) if bibf.exists() else set())
say(f"  {ok(not (cites - bib))}cited but not in bibliography: {sorted(cites - bib) or 'none'}")
say(f"  {ok(not (bib - cites))}in bibliography but never cited: {sorted(bib - cites) or 'none'}")

say("\n=== 5. NUMBER MACROS ===")
defined = {}
for v in value_files:
    for line in (P / v).read_text(encoding="utf-8").splitlines():
        m = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}", line)
        if m:
            defined[m.group(1)] = (m.group(2), v)
used = set(re.findall(r"(?<!\\)\\([A-Za-z]+)", body))
say(f"  macros defined: {len(defined)}   used in paper: {len(used & set(defined))}")
check = [k for k, (val, _) in defined.items() if "CHECK" in val]
say(f"  {ok(not check)}macros containing [CHECK]: {check or 'none'}")
unused = sorted(set(defined) - used)
say(f"  -- defined but not used ({len(unused)}): {', '.join(unused) if unused else 'none'}")

say("\n=== 6. EXPERIMENTS -> EVIDENCE IN PAPER ===")
EXP = [
    ("Main six-dataset run", "results/run_level.csv", ["table_collapse", "pairedBWorse"]),
    ("Monte Carlo collapse prediction", "results/collapse_theory_vs_observed.csv", ["rMain"]),
    ("Independent-draw replication", "results/collapse_independent_draws.csv", ["rIndependent"]),
    ("Agreement on non-trivial conditions", "results/collapse_agreement.csv", ["rNonTrivial"]),
    ("Closed-form approximation", "results/deep_closed_form.csv", ["cfR"]),
    ("Exact elimination + synthetic size", "results/deep_synthetic_size.csv", ["elimMaxDiff", "elimination_vs_synthetic_size"]),
    ("Smoothing sensitivity", "results/deep_smoothing.csv", ["ckdSmoothMid"]),
    ("Gaussian / MST extension", "results/gaussian_extension.csv", ["mstElimCkdOne", "mstElimCkdOneLow"]),
    ("Fidelity (class error, feature TV)", "results/fidelity.csv", ["table_fidelity"]),
    ("Unweighted LR sensitivity", "results/unweighted_lr.csv", ["realUnwBeats"]),
    ("Two-level bootstrap AUROC", "tables/table_utility_auroc_ci2_LR.tex", ["table_utility_auroc_ci2_LR"]),
    ("Random-forest AUROC", "tables/table_utility_auroc_ci_RF.tex", ["table_utility_auroc_ci_RF"]),
    ("Paired allocation comparisons", "results/paired_allocation_by_dataset.csv", ["pairedBWorse", "pairedCBetter"]),
    ("Missingness-only models", "results/masks_only.csv", ["maskAucCkd", "maskAucHepatitis"]),
    ("No-information Brier references", "results/no_information_by_dataset.csv", ["noInfoBrier"]),
    ("CKD common-pipeline rerun", "results/ckd_unified_run_level.csv", ["ckdUniA", "ckdAucMaxDiff"]),
    ("Binned collapse-vs-x figure", "figures/collapse_vs_count_to_noise.png", ["collapse_vs_count_to_noise"]),
    ("Theory-vs-observed figure", "figures/collapse_theory_vs_observed.png", ["collapse_theory_vs_observed"]),
    ("Fidelity trade-off figure", "figures/fidelity_tradeoff.png", ["fidelity_tradeoff"]),
]
for name, f, toks in EXP:
    exists = (P / f).exists()
    present = [t for t in toks if t in body]
    status = "OK " if exists and len(present) == len(toks) else ("PART" if present else "--  ")
    say(f"  {status} {name:<38} file: {'yes' if exists else 'MISSING'}   in paper: {', '.join(present) or 'NOT USED'}")

say("\n=== 7. PLACEHOLDERS AND CHECKS LEFT ===")
for i, line in enumerate(tex.splitlines(), 1):
    if "[FILL" in line or "%VERIFY" in line or "%SOURCE" in line:
        say(f"  line {i}: {line.strip()[:110]}")

say("\n=== 8. OVERLEAF FOLDER IN SYNC WITH SOURCE ===")
h = lambda f: hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else None
pairs = [("manuscript/paperB.tex", "overleaf/paperB.tex")] + [(t, "overleaf/" + t) for t in inputs] + [(g, "overleaf/" + g) for g in graphics]
stale = [a for a, b in pairs if h(P / a) != h(P / b)]
say(f"  {ok(not stale)}files differing from source: {stale or 'none'}")

report = "\n".join(out)
print(report)
(P / "results" / "completeness_report.txt").write_text(report + "\n", encoding="utf-8")
print("\nSaved: results/completeness_report.txt")
