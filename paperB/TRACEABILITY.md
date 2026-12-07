# Traceability of manuscript artefacts

Each table, value file and figure used by `manuscript/paperB.tex`, whether it exists, and the scripts that name it.

| Artefact | Exists | Scripts |
|---|---|---|
| `tables/values.tex` | yes | audit_manuscript.py, bootstrap_two_level.py, check_preprint.py, collapse_agreement.py, collapse_independent.py, consistency_sim.py, consistency_sim2.py, consistency_sim3.py, extract_phase1_config.py, fix_weaknesses.py, make_ckd_values.py, make_deep_values.py, make_manuscript_values.py, make_more_values.py, mst_bounds.py, phase1_finalize.py, preprint_values.py, run_paperB.py, show_v1.py, tradeoff_values.py |
| `tables/values_extra.tex` | yes | make_more_values.py |
| `tables/values_mst.tex` | yes | mst_bounds.py |
| `tables/values_deep.tex` | yes | make_deep_values.py |
| `tables/values_ckd.tex` | yes | make_ckd_values.py |
| `tables/values_phase1.tex` | yes | phase1_finalize.py |
| `tables/values_preprint.tex` | yes | preprint_values.py |
| `tables/values_tradeoff.tex` | yes | tradeoff_values.py |
| `tables/table_presence_bound.tex` | yes | phase1_finalize.py |
| `tables/table_datasets.tex` | yes | make_manuscript_values.py |
| `tables/table_tradeoff.tex` | yes | tradeoff_values.py |
| `tables/table_fractions.tex` | yes | tradeoff_values.py |
| `tables/table_collapse_exact.tex` | yes | audit_manuscript.py, make_manuscript_values.py, phase1_finalize.py |
| `tables/table_fidelity.tex` | yes | audit_manuscript.py, fix_weaknesses.py |
| `tables/table_utility_auroc_ci2_LR.tex` | yes | audit_manuscript.py, bootstrap_two_level.py |
| `figures/elimination_vs_synthetic_size.png` | yes | audit_manuscript.py, make_deep_values.py |
| `figures/phase1_presence_tradeoff.png` | yes | consistency_sim3.py, phase1_finalize.py |
