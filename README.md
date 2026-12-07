# Minority-Class Elimination in Budget-Split DP Histogram Synthesis

[![DOI](https://zenodo.org/badge/github/1487157563.svg)](https://doi.org/10.5281/zenodo.24940908)

Code, results and manuscript source for:

**Minority-Class Elimination in Budget-Split Differentially Private Histogram Synthesis for Small Clinical Datasets**

Siva Rama Surya Nandh Amalakanti (Independent Researcher, Kakinada, India; ORCID [0009-0008-7691-231X](https://orcid.org/0009-0008-7691-231X))

Archived version used in the paper: https://doi.org/10.5281/zenodo.24940909

## Contents
- `paperB/code/` - experiment, analysis and figure scripts
- `paperB/results/` - result files behind every number in the paper
- `paperB/tables/`, `paperB/figures/`, `paperB/manuscript/` - LaTeX tables, figures and manuscript source
- `paperB/configs/bins_paperB.json` - fixed bins and categorical domains
- `paper4/` - chronic kidney disease locked split, loader and original-run results

## Reproduce
```
python -m pip install -r requirements.txt
python paperB/code/download_data.py          # downloads UCI data and verifies SHA-256
python paperB/code/run_paperB.py --check
python paperB/code/run_paperB.py --run       # ~35 min; move results/run_level.csv aside first
python paperB/code/collapse_theory.py
python paperB/code/collapse_independent.py
python paperB/code/summarize_paperB.py
python paperB/code/paired_by_dataset.py
python paperB/code/fix_weaknesses.py all
python paperB/code/deep_checks.py
python paperB/code/ckd_unified.py
python paperB/code/bootstrap_two_level.py
python paperB/code/make_figures.py
python paperB/code/make_deep_values.py
python paperB/code/make_manuscript_values.py
python paperB/code/make_more_values.py
python paperB/code/mst_bounds.py
python paperB/code/make_ckd_values.py
python paperB/code/audit_manuscript.py
```

## Data
Six public UCI Machine Learning Repository datasets (CC BY 4.0): Chronic Kidney Disease (doi:10.24432/C5G020),
Heart Disease (doi:10.24432/C52P4X), Heart Failure Clinical Records (doi:10.24432/C5Z89R), ILPD (doi:10.24432/C5D02C),
Hepatitis (doi:10.24432/C5Q59J), Cervical Cancer Risk Factors (doi:10.24432/C5Z310). Raw files are not redistributed
here except the chronic kidney disease locked split; use `download_data.py`.

## Licence
Code: MIT. Datasets remain under their original CC BY 4.0 licences.
