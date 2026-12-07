"""Generate LaTeX number macros and tables for the Paper B manuscript from result CSVs (incl. CKD from paper4)."""
import collections
import csv
import sys
from pathlib import Path

import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
P4 = PAPERB.parent / "paper4"
sys.path.insert(0, str(PAPERB / "code"))
sys.path.insert(0, str(P4 / "colab"))
import run_paperB as rp
from run_mst_aim_colab import load_study

RES, TAB = PAPERB / "results", PAPERB / "tables"
TAB.mkdir(exist_ok=True)
ORDER = ["ckd", "heart_disease", "heart_failure", "ilpd", "hepatitis", "cervical_cancer"]
MAC = dict(ckd="Ckd", heart_disease="HeartDisease", heart_failure="HeartFailure", ilpd="Ilpd",
           hepatitis="Hepatitis", cervical_cancer="Cervical")
LABEL = dict(ckd="Chronic kidney disease", heart_disease="Heart disease (Cleveland)", heart_failure="Heart failure",
             ilpd="Indian liver patient", hepatitis="Hepatitis", cervical_cancer="Cervical cancer (biopsy)")


def read(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


M = {}


def mac(name, value):
    assert name.isalpha(), name
    M[name] = str(value)


# ---- combine CKD (paper4) and paper B rows
rows = read(RES / "run_level.csv")
for r in read(P4 / "results" / "allocation_replicated.csv"):
    r["dataset"] = "ckd"
    rows.append(r)
for r in read(P4 / "results" / "baseline_run_level.csv"):
    if r["arm"] == "real_only":
        r["dataset"] = "ckd"
        rows.append(r)

# ---- 1. dataset table
info = {}
x, y, _, sizes, test, subs = load_study()
tr_ckd = subs[SEEDS := rp.SEEDS[0], 1.0] if False else subs[rp.SEEDS[0], 1.0]
info["ckd"] = dict(N=len(y), F=len(sizes), pos=int(y.sum()), tr=len(tr_ckd), va=80, te=len(test),
                   n0=int((y[tr_ckd] == 0).sum()), n1=int((y[tr_ckd] == 1).sum()), miss=float((x == 0).mean()))
for name in ORDER[1:]:
    x, y, feats, sizes, st = rp.load(name)
    tr, va, te = rp.split_indices(y)
    info[name] = dict(N=len(y), F=len(sizes), pos=int(y.sum()), tr=len(tr), va=len(va), te=len(te),
                      n0=int((y[tr] == 0).sum()), n1=int((y[tr] == 1).sum()), miss=float((x == 0).mean()))
lines = [r"\begin{tabular}{lrrrcrr}", r"\toprule",
         r"Dataset & Records & $F$ & Positive (\%) & Train/val/test & $m$ at 10\% & Missing cells (\%) \\", r"\midrule"]
for d in ORDER:
    i = info[d]
    m10 = min(round(i["n0"] * 0.1), round(i["n1"] * 0.1))
    m10s = str(m10) if m10 >= rp.MIN_CLASS else f"{m10} (skipped)"
    lines.append(f'{LABEL[d]} & {i["N"]} & {i["F"]} & {100 * i["pos"] / i["N"]:.1f} & '
                 f'{i["tr"]}/{i["va"]}/{i["te"]} & {m10s} & {100 * i["miss"]:.1f} \\\\')
    mac(f"records{MAC[d]}", i["N"])
    mac(f"features{MAC[d]}", i["F"])
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "table_datasets.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---- 2. collapse: main run (observed), theory (expected), independent draws
obs = collections.defaultdict(lambda: [0, 0])
for r in rows:
    if r["arm"] == "tstr" and r["classifier"] == "LR":
        obs[r["dataset"], r["variant"]][0] += r["synthetic_single_class"] == "True"
        obs[r["dataset"], r["variant"]][1] += 1
th = read(RES / "collapse_theory_vs_observed.csv")
exp_main = collections.defaultdict(float)
for r in th:
    exp_main[r["dataset"], r["variant"]] += float(r["predicted_single_class"]) * int(r["observed_n"])
p = np.array([float(r["predicted_single_class"]) for r in th])
o = np.array([float(r["observed_rate"]) for r in th])
mac("rMain", f"{np.corrcoef(p, o)[0, 1]:.3f}")
mac("nConditions", len(th))
ind = read(RES / "collapse_independent_draws.csv")
ind_tot = collections.defaultdict(lambda: [0, 0, 0.0])
cond = collections.defaultdict(lambda: [0, 0, 0.0])
for r in ind:
    k = (r["dataset"], r["variant"])
    ind_tot[k][0] += int(r["collapsed"])
    ind_tot[k][1] += int(r["draws"])
    ind_tot[k][2] += float(r["predicted"]) * int(r["draws"])
    c = cond[r["dataset"], r["variant"], r["fraction"], r["epsilon"]]
    c[0] += int(r["collapsed"])
    c[1] += int(r["draws"])
    c[2] = float(r["predicted"])
mac("rIndependent", f"{np.corrcoef([v[2] for v in cond.values()], [v[0] / v[1] for v in cond.values()])[0, 1]:.3f}")
lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
         r" & \multicolumn{3}{c}{Main run: observed/fits (expected)} & \multicolumn{3}{c}{Independent draws: observed/draws (expected)} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Dataset & A & B & C & A & B & C \\", r"\midrule"]
for d in ORDER:
    cells = []
    for v in rp.VARIANTS:
        c, n = obs[d, v]
        cells.append(f"{c}/{n} ({exp_main[d, v]:.0f})")
        mac(f"collapse{MAC[d]}{v}", c)
        mac(f"fits{MAC[d]}{v}", n)
        mac(f"collapsePct{MAC[d]}{v}", f"{100 * c / n:.1f}")
    for v in rp.VARIANTS:
        c, n, e = ind_tot[d, v]
        cells.append(f"{c}/{n} ({e:.0f})")
    lines.append(f"{LABEL[d]} & " + " & ".join(cells) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "table_collapse.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---- 3. utility: LR AUROC, fractions 10% / 25%, real vs A/B/C at eps 1 and 4
au = collections.defaultdict(list)
for r in rows:
    if r["classifier"] != "LR" or r["fraction"] not in ("0.1", "0.25"):
        continue
    if r["arm"] == "real_only":
        au[r["dataset"], r["fraction"], "real"].append(float(r["auroc"]))
    elif r["arm"] == "tstr" and r["epsilon"] in ("1.0", "4.0"):
        au[r["dataset"], r["fraction"], f'{r["variant"]}{float(r["epsilon"]):g}'].append(float(r["auroc"]))
cols = ["real", "A1", "B1", "C1", "A4", "B4", "C4"]
lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r" & & & \multicolumn{3}{c}{$\varepsilon=1$} & \multicolumn{3}{c}{$\varepsilon=4$} \\",
         r"\cmidrule(lr){4-6}\cmidrule(lr){7-9}",
         r"Dataset & Fraction & Real & A & B & C & A & B & C \\", r"\midrule"]
for d in ORDER:
    for f in ("0.1", "0.25"):
        vals = [f"{np.mean(au[d, f, c]):.3f}" if au.get((d, f, c)) else "--" for c in cols]
        lines.append(f"{LABEL[d]} & {int(float(f) * 100)}\\% & " + " & ".join(vals) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "table_utility_auroc.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

# ---- 4. masks-only AUROC and no-information Brier
for r in read(RES / "masks_only.csv"):
    if r.get("masks_only_auroc"):
        mac(f"maskAuc{MAC[r['dataset']]}", f"{float(r['masks_only_auroc']):.2f}")
claims = {r["key"]: r["value"] for r in read(P4 / "results" / "manuscript_claim_values.csv")}
mac("maskAucCkd", f"{float(claims['maskAuc']):.3f}")
for r in read(RES / "no_information_by_dataset.csv"):
    mac(f"noInfoBrier{MAC[r['dataset']]}", f"{float(r['brier_train_prevalence']):.3f}")

# ---- 5. paired comparison summary (new datasets, LR, tstr, AUROC)
pc = collections.Counter()
for r in read(RES / "paired_allocation_by_dataset.csv"):
    if r["classifier"] == "LR" and r["arm"] == "tstr" and r["metric"] == "auroc":
        pc[r["comparison"], r["direction"]] += 1
        pc[r["comparison"], "total"] += 1
for comp, tag in (("B-A", "B"), ("C-A", "C")):
    for dname, dtag in (("better", "Better"), ("worse", "Worse"), ("total", "Total")):
        mac(f"paired{tag}{dtag}", pc[comp, dname])

(TAB / "values.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n", encoding="utf-8")
print(f"Wrote {len(M)} macros to tables/values.tex and 3 tables:")
for k in ("rMain", "rIndependent", "nConditions", "pairedBWorse", "pairedBBetter", "pairedBTotal",
          "pairedCWorse", "pairedCBetter", "pairedCTotal", "maskAucCkd"):
    print(f"  {k} = {M[k]}")
print("\n" + (TAB / "table_collapse.tex").read_text(encoding="utf-8"))
