"""Extra LaTeX macros for the revised Paper B manuscript."""
import collections, csv, json
from pathlib import Path
import numpy as np

PAPERB = Path(__file__).resolve().parents[1]
P4 = PAPERB.parent / "paper4"
RES, TAB = PAPERB / "results", PAPERB / "tables"
M = {}


def mac(k, v):
    assert k.isalpha(), k
    M[k] = str(v)


def read(p):
    with Path(p).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


for r in read(RES / "collapse_agreement.csv"):
    if r["subset"] == "predicted>=0.01":
        mac("rNonTrivial", r["r"]); mac("nNonTrivial", r["n"])
        mac("slopeNonTrivial", f'{float(r["slope"]):.2f}'); mac("maeNonTrivial", f'{float(r["mae"]):.3f}')

g = read(RES / "gaussian_extension.csv")
for r in g:
    if r["dataset"] == "ckd" and r["fraction"] == "0.1" and r["epsilon"] in ("1.0", "4.0"):
        t = {"1.0": "One", "4.0": "Four"}[r["epsilon"]]
        mac(f"lapElimCkd{t}", f'{float(r["p_elim_laplace_equal"]):.2f}')
        mac(f"gaussElimCkd{t}", f'{float(r["p_elim_gauss_equal"]):.2f}')
        mac(f"mstElimCkd{t}", f'{float(r["p_elim_mst_oneway"]):.2f}')
        mac(f"mstSigmaCkd{t}", f'{float(r["sigma_mst_oneway"]):.0f}')
smallest = {d: ("0.25" if d == "hepatitis" else "0.1") for d in {r["dataset"] for r in g}}
mst1 = [float(r["p_elim_mst_oneway"]) for r in g if r["fraction"] == smallest[r["dataset"]] and r["epsilon"] == "1.0"]
mac("mstElimMin", f"{min(mst1):.2f}"); mac("mstElimMax", f"{max(mst1):.2f}")

agg = collections.defaultdict(lambda: [[], []])
for r in read(RES / "fidelity.csv"):
    if r["fraction"] in ("0.1", "0.25") and r["epsilon"] in ("1.0", "4.0"):
        agg[r["dataset"], r["variant"]][0].append(float(r["class_prop_error"]))
        agg[r["dataset"], r["variant"]][1].append(float(r["feature_tv"]))
ds = sorted({d for d, _ in agg})
for v in "ABC":
    ce = [np.mean(agg[d, v][0]) for d in ds]
    mac(f"classErr{v}Min", f"{min(ce):.2f}"); mac(f"classErr{v}Max", f"{max(ce):.2f}")
mac("featTvBAboveA", sum(np.mean(agg[d, "B"][1]) > np.mean(agg[d, "A"][1]) for d in ds))
mac("featTvCBelowA", sum(np.mean(agg[d, "C"][1]) < np.mean(agg[d, "A"][1]) for d in ds))
mac("nFidelityDatasets", len(ds))

noinfo = {r["dataset"]: float(r["brier_train_prevalence"]) for r in read(RES / "no_information_by_dataset.csv")}
cell = collections.defaultdict(list)
for r in read(RES / "unweighted_lr.csv"):
    if r["fraction"] not in ("0.1", "0.25"):
        continue
    if r["arm"] == "real_only":
        cell[r["dataset"], r["fraction"], "real"].append(float(r["brier"]))
    elif r["epsilon"] in ("1.0", "4.0"):
        cell[r["dataset"], r["fraction"], r["variant"] + r["epsilon"]].append(float(r["brier"]))
real = [k for k in cell if k[2] == "real"]; syn = [k for k in cell if k[2] != "real"]
mac("realUnwBeats", sum(np.mean(cell[k]) < noinfo[k[0]] for k in real)); mac("realUnwCells", len(real))
mac("synUnwBeats", sum(np.mean(cell[k]) < noinfo[k[0]] for k in syn)); mac("synUnwCells", len(syn))

stats = json.loads((PAPERB / "logs" / "run_paperB.json").read_text(encoding="utf-8"))["dataset_stats"]
mac("dupIlpd", stats["ilpd"]["exact_duplicate_rows_removed"])
mac("dupCervical", stats["cervical_cancer"]["exact_duplicate_rows_removed"])
raw = (PAPERB / "logs" / "validate_classifiers.txt").read_bytes()
text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
last = [l for l in text.splitlines() if "Largest difference" in l][-1]
mac("rfMaxDiff", f'{float(last.split("RF")[1].strip()):.3f}')

above = [float(r["observed_rate"]) for r in read(RES / "collapse_theory_vs_observed.csv")
         if r["variant"] == "A" and float(r["m_minority"]) * float(r["epsilon"]) / (2 * (int(r["F"]) + 1)) > 5]
mac("nAboveFive", len(above)); mac("maxRateAboveFive", f"{max(above):.3f}")

try:
    pr = [r for r in read(P4 / "results" / "allocation_paired.csv")
          if r["arm"] == "tstr" and r["exclude_fallback_pairs"] == "True"]
    mac("ckdBWorse", sum(float(r["lo"]) > 0 for r in pr if r["comparison"] == "B-A"))
    mac("ckdCBetter", sum(float(r["hi"]) < 0 for r in pr if r["comparison"] == "C-A"))
    mac("ckdPairedTotal", sum(r["comparison"] == "B-A" for r in pr))
except (KeyError, FileNotFoundError) as exc:
    cols = list(read(P4 / "results" / "allocation_paired.csv")[0]) if (P4 / "results" / "allocation_paired.csv").exists() else []
    print(f"!! CKD paired counts not computed ({exc}); columns: {cols}")
    for k in ("ckdBWorse", "ckdCBetter", "ckdPairedTotal"):
        M[k] = r"\textbf{[CHECK]}"

(TAB / "values_extra.tex").write_text("\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()) + "\n", encoding="utf-8")
for k, v in M.items():
    print(f"{k} = {v}")
