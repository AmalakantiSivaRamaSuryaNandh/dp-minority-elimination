# Minority-Class Clipping, Omission and False Presence in Budget-Split Differentially Private Histogram Synthesis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24940908.svg)](https://doi.org/10.5281/zenodo.24940908)

Code, configurations, saved results, tables, figures and LaTeX source for the preprint (version 1.1.0).
`paperB/TRACEABILITY.md` maps every table, value file and figure in the manuscript to the scripts that produce it.

## Contents

| Path | What it contains |
|---|---|
| `paperB/manuscript/` | `paperB.tex`, `references.bib` |
| `paperB/code/` | analysis scripts (each has a docstring) |
| `paperB/configs/phase1_config.json` | training counts and feature-domain sizes for the six configurations |
| `paperB/results/` | saved outputs, logs and provenance (`consistency_sim3_provenance.json`) |
| `paperB/tables/`, `paperB/figures/` | generated tables, value macros and figures |
| `paperB/RESEARCH_AUDIT.md` | issues, decisions, corrections and results |
| `paper4/` | earlier CKD study; Paper B uses only its data loader, fixed bins and split |

## Reproduce the class-level results (no raw data needed)

    pip install -r requirements.txt
    cd paperB
    python code/consistency_sim3.py --test
    python code/consistency_sim3.py          # about 10 minutes
    python code/phase1_finalize.py
    python code/preprint_values.py
    python code/tradeoff_values.py
    python code/check_preprint.py

## Raw data (needed only for pipeline-level results)

The UCI datasets (CC BY 4.0) are not redistributed. Download them from the DOIs cited in the paper and place
them at the file names in `DATASETS` in `paperB/code/run_paperB.py` (CKD: `load_study` in
`paper4/colab/run_mst_aim_colab.py`). Pipeline-level results (pipeline single-class counts, fidelity, appendix
AUROC) are provided as saved outputs; regenerating them requires the raw data.

## Privacy note

Research code with fixed public seeds and floating-point Laplace sampling: suitable for reproducing the
analysis, not for releasing confidential data.

## Citation and licence

Cite the Zenodo record (concept DOI above). Code: MIT. Data: CC BY 4.0 (UCI).