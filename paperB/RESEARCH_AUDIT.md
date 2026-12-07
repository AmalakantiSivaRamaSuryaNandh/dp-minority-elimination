# RESEARCH_AUDIT.md - Paper B (minority-class loss in DP histogram synthesis)

Every entry states its evidence. Status: OPEN, FIX-PREPARED (written, not yet applied
and verified), FIXED (applied and verified), CONFIRMED (checked, no change), WONTFIX (reason).

## 1. Issues

| ID | Sev | Issue | Evidence | Status |
|---|---|---|---|---|
| I-01 | High | Allocation comparisons ("11 of 38") use percentile bootstrap over 5 seed-level differences: undercoverage; an exact sign-flip test cannot reach p<0.05 with 5 pairs | paired_by_dataset.py 16-30 | OPEN: descriptive only in preprint; repeated splits in Phase 2 |
| I-02 | High | Analytical MST probabilities use add/remove sigma; this paper uses replace-one (L2 sensitivity sqrt 2) | fix_weaknesses.py 77-78 | OPEN: recompute with sqrt 2 or remove |
| I-03 | High | Related work omits DP naive Bayes (Vaidya et al. 2013) and consistency post-processing (Hay et al. 2010; Lee, Wang and Kifer 2015; McKenna et al. 2019; Zhu et al. 2021, 2022) | literature check 2026-12-07 | OPEN |
| I-04 | High | No non-private run of the same synthesizer | manuscript | OPEN: Phase 2 |
| I-05 | High | Paper 4 CKD noise sensitivity not inspected | inventory 1 stopped inside paper4 venv | OPEN: inventory 2 |
| I-06 | Med | "50 draws per condition" should be 50 per split, 250 per condition | Table 2 totals | FIX-PREPARED |
| I-07 | Med | Statistics paragraph says all AUROC intervals use the two-level bootstrap; RF uses a seed bootstrap | bootstrap_two_level.py, fix_weaknesses.py | FIX-PREPARED |
| I-08 | Med | Manuscript mentions a "preliminary PrivBayes run"; paper4 has run_privbayes.py and diagnostics | inventory 1 | OPEN: report what was run, or remove |
| I-09 | Med | "Augmentation differences small and inconclusive" has no supporting number | manuscript 5.7 | OPEN |
| I-10 | Med | Validation split used only by the validation-gated augmentation arm (not reported) | run_paperB.py 355-358 | OPEN: state in Methods |
| I-11 | Med | Phase 1 v1 used d=4 placeholder, approximate counts, a minority-identity parametrisation and a zero-rate criterion that favours the posterior mean | consistency_sim.py, commit 865b285 | FIX-PREPARED: consistency_sim2.py |
| I-12 | Low | v1 E6 weighted median returned the lower median (bias towards label 0 when weights split evenly) | code review | FIX-PREPARED: midpoint in v2 |
| I-13 | Med | Correlations over 345 conditions inflated by near-zero conditions | deep_checks.py | OPEN |
| I-14 | Med | Figure 3 pools settings with different M, N, s; x alone does not determine single-class rate | manuscript | OPEN |
| I-15 | Med | Balanced class weights distort probabilities; unweighted LR must be primary for Brier and calibration | run_paperB.py | OPEN: Phase 2 |
| I-16 | Med | Smoothing s>0 forces p >= s/(n+2s), so an absent class still appears in synthetic data | analytical | OPEN: quantified in Phase 1 v2 |
| I-17 | Low | Third-party environments and packages stored inside paper4/ | inventory 1 | OPEN: check git tracking |

## 2. Confirmed

- C-01 run_paperB.py noise: diffprivlib Laplace(sensitivity=2) if installed, else numpy scale 2/budget; diffprivlib not installed, so the five new datasets used numpy noise (lines 93-102).
- C-02 Unknown category and numeric clipping implemented (run_paperB.py 218-243).
- C-03 Versions on 2026-12-07: Python 3.12.10, NumPy 2.5.4, SciPy 1.18.1, scikit-learn 1.9.1, pandas 3.1.0.
- C-04 CKD domains (paper4/colab/data/bins.json): 13,11,13,11,11,21,10,11,11,11,11,7,8,8, ten 4s; sum 1/d = 3.8307. Class-count sd at eps=1, allocation A: single cell 70.71; reconciled 50.00; inverse-variance pooled 22.75; scalar plus row sums 20.71. Author's calculation independently reproduced.
- C-05 Phase 1 v1 tests passed (main run executes only after passing); outputs committed in 865b285.

## 3. Decisions (fixed before Phase 1 v2 results were seen)

- D-01 Adjacency: replace-one, n public. Estimators that use n are valid only under this convention.
- D-02 Estimators estimate the count of a fixed label (label 1). The true minority identity is used only for evaluation.
- D-03 Estimator selection for Phase 2 uses simulation only, never real test data. Rule: lowest mean RMSE of the implied label-1 count over the CKD n=24 grid (n1 = 0,1,2,3,5,9,12) at eps 1 and 4, allocation A, s=0.5, subject to false presence at n1=0 not exceeding E0 by more than 0.02. Posterior variants may be selected only if prior sensitivity is reported.
- D-04 Phase 2 primary outcomes: absolute class-proportion error; probability that a class present in training data is absent from the synthetic sample; AUROC, Brier score, calibration intercept and slope of unweighted LR trained on synthetic data. Primary contrast: selected estimator vs original under allocation A, eps 1 and 4, smallest eligible fraction and 25%. All other contrasts exploratory.
- D-05 Phase 2 arms: (1) private prior + private features; (2) improved private prior + same private features; (3) improved prior + projected feature rows; (4) exact prior + private features [NON-PRIVATE ORACLE]; (5) private prior + exact features [NON-PRIVATE DIAGNOSTIC]; (6) fully non-private histogram synthesis [NON-PRIVATE].
- D-06 Inference: 20 repeated stratified 60/20/20 splits; independent noise and sampling seeds; paired split-level differences with mean, 95% interval and the corrected resampled t-test of Nadeau and Bengio (2003; verify reference before citing); splits overlap and are not independent cohorts.
- D-07 Unweighted LR primary for Brier and calibration; balanced-weight LR and RF secondary.
- D-08 Scope: six datasets; no new datasets or synthesizers unless evidence requires.

## 4. Experiment log

- E-01 2026-12-07 consistency_sim.py v1 (865b285): estimators E0-E6, d=4 placeholder. Superseded by v2 because of I-11 and I-12. Results kept for the record, not for the paper.
- E-02 consistency_sim2.py v2: pending.

## 5. Questions for the author

- Q-01 Earliest application deadline (decides preprint timing).

## Update 2026-12-08

### Status changes
- I-11, I-12: FIXED (consistency_sim2.py, commit 9a06dc8; tests T6-T9 passed).
- I-17: CONFIRMED: no third-party environment or package files tracked by git (count 0).
- I-05: OPEN; trace in audit_paper4_trace.txt. Decision D-10 removes the paper's dependence on it.

### New issues
| ID | Sev | Issue | Evidence | Status |
|---|---|---|---|---|
| I-18 | Med | Closed-form single-class approximation has max abs error 0.073 against exact quadrature | consistency_sim_theory.csv | OPEN: report quadrature values; heuristic only as intuition with its error |
| I-19 | High | MST is analysed under add/remove. Replace-one conversion must cover selection (exponential mechanism) and measurements; sqrt 2 covers Gaussian histogram measurement only. Safe generic conversion: zCDP group privacy, rho_replace = 4 rho_addremove (Bun and Steinke 2016; verify) | analysis | OPEN: D-13 |
| I-20 | Med | Pooled clipped estimators lose the minority more often than E0 at extreme noise (CKD n=24, eps 1, n1=9: P(no label-1) 0.223 vs 0.180) | consistency_sim2_log.txt | RESULT: report as negative finding |
| I-21 | Med | Smoothing s=0.5 alone: non-private oracle includes an absent class in 38% of 24-record samples | consistency_sim2_log.txt | RESULT |
| I-22 | Med | Posterior means are prior-driven and never produce absence (false presence ~1.00 at n1=0) | consistency_sim2_log.txt | RESULT: negative control only (D-12) |

### Decisions
- D-03 APPLIED to v2 (CKD n=24, n1 0..12, A, s=0.5, eps 1 and 4; mean RMSE of implied count, computed from consistency_sim2_log.txt): E0 9.19, E1 10.07, E2 8.55, E3 7.67, E4 7.28, E5_map 7.47, E6 8.35. Posterior means excluded by the false-presence constraint. SELECTED: E4 (sensitivity-one class count + inverse-variance pooling of feature row sums). Secondary: E3 (pure post-processing). E5_map reported.
- D-09 (fixed before Phase 2): second primary contrast, class share 0.20 vs equal split under E0. Basis: simulation only (CKD n=24, eps 4: E0 RMSE 7.4-7.8 under A vs 2.1-2.7 at share 0.20; per-feature budget falls 17%).
- D-10 All CKD numbers in the paper come from the common pipeline (sensitivity 2). Paper 4 numbers used only if traced and matching.
- D-11 s=0 fallbacks: E0 with both class cells <= 0 -> p = 0.5; feature row with zero total -> uniform over its domain. Frequencies reported.
- D-12 Posterior-mean estimators are a negative control, not used in Phase 2.
- D-13 Analytic MST probabilities removed from the preprint; journal version reports MST/AIM only with a documented replace-one conversion of the whole mechanism.

### Theory added
- T-01 For any eps-DP synthesizer under replace-one adjacency: P(no label-1 record | n1=k) >= exp(-k eps) P(no label-1 record | n1=0) (group privacy). Tested empirically in consistency_sim3.py as an implementation check.
- T-02 AUROC invariance: exact for the fixed naive Bayes score; population-level for unpenalised LR on model-generated data (prior and class weights change only the intercept; Prentice and Pyke 1979, verify); broken by L2 penalty, finite synthetic samples, single-class fallback and RF.

### Checklist A: minimum for a credible preprint
- [ ] A1 Paper 4 noise traced, or all CKD numbers from the common pipeline (D-10)
- [ ] A2 Analytic MST numbers removed (D-13)
- [ ] A3 Allocation-utility comparisons reported descriptively (I-01)
- [ ] A4 Related work: DP naive Bayes; consistency post-processing; post-processing bias (I-03)
- [ ] A5 Exact quadrature replaces the heuristic approximation (I-18)
- [ ] A6 Phase 1 v3 on six datasets with real configuration, negative findings included
- [ ] A7 Presence/loss proposition T-01 with proof
- [ ] A8 Wording fixes I-06 to I-10; AI statement; one title everywhere
- [ ] A9 New Zenodo version with code, configs and provenance
- [ ] A10 Every number in the paper regenerated by script from saved outputs

### Checklist B: additional for a journal submission
- [ ] B1 Phase 2 six-arm decomposition with non-private baselines (D-05), E4 and class-share 0.20 arms
- [ ] B2 20 repeated splits; corrected resampled t; primary contrasts as pre-specified (D-04, D-06, D-09)
- [ ] B3 Unweighted LR primary for Brier and calibration; AUPRC; minority precision and recall
- [ ] B4 Feature-row projection estimator and fallback frequencies (D-11)
- [ ] B5 MST/AIM only with documented accounting (I-19)
- [ ] B6 Systematic literature search with documented queries
- [ ] B7 Manuscript rewritten in the author's own words; venue chosen

## Update 2026-12-08

### Status changes
- I-11, I-12: FIXED (consistency_sim2.py, commit 9a06dc8; tests T6-T9 passed).
- I-17: CONFIRMED: no third-party environment or package files tracked by git (count 0).
- I-05: OPEN; trace in audit_paper4_trace.txt. Decision D-10 removes the paper's dependence on it.

### New issues
| ID | Sev | Issue | Evidence | Status |
|---|---|---|---|---|
| I-18 | Med | Closed-form single-class approximation has max abs error 0.073 against exact quadrature | consistency_sim_theory.csv | OPEN: report quadrature values; heuristic only as intuition with its error |
| I-19 | High | MST is analysed under add/remove. Replace-one conversion must cover selection (exponential mechanism) and measurements; sqrt 2 covers Gaussian histogram measurement only. Safe generic conversion: zCDP group privacy, rho_replace = 4 rho_addremove (Bun and Steinke 2016; verify) | analysis | OPEN: D-13 |
| I-20 | Med | Pooled clipped estimators lose the minority more often than E0 at extreme noise (CKD n=24, eps 1, n1=9: P(no label-1) 0.223 vs 0.180) | consistency_sim2_log.txt | RESULT: report as negative finding |
| I-21 | Med | Smoothing s=0.5 alone: non-private oracle includes an absent class in 38% of 24-record samples | consistency_sim2_log.txt | RESULT |
| I-22 | Med | Posterior means are prior-driven and never produce absence (false presence ~1.00 at n1=0) | consistency_sim2_log.txt | RESULT: negative control only (D-12) |

### Decisions
- D-03 APPLIED to v2 (CKD n=24, n1 0..12, A, s=0.5, eps 1 and 4; mean RMSE of implied count, computed from consistency_sim2_log.txt): E0 9.19, E1 10.07, E2 8.55, E3 7.67, E4 7.28, E5_map 7.47, E6 8.35. Posterior means excluded by the false-presence constraint. SELECTED: E4 (sensitivity-one class count + inverse-variance pooling of feature row sums). Secondary: E3 (pure post-processing). E5_map reported.
- D-09 (fixed before Phase 2): second primary contrast, class share 0.20 vs equal split under E0. Basis: simulation only (CKD n=24, eps 4: E0 RMSE 7.4-7.8 under A vs 2.1-2.7 at share 0.20; per-feature budget falls 17%).
- D-10 All CKD numbers in the paper come from the common pipeline (sensitivity 2). Paper 4 numbers used only if traced and matching.
- D-11 s=0 fallbacks: E0 with both class cells <= 0 -> p = 0.5; feature row with zero total -> uniform over its domain. Frequencies reported.
- D-12 Posterior-mean estimators are a negative control, not used in Phase 2.
- D-13 Analytic MST probabilities removed from the preprint; journal version reports MST/AIM only with a documented replace-one conversion of the whole mechanism.

### Theory added
- T-01 For any eps-DP synthesizer under replace-one adjacency: P(no label-1 record | n1=k) >= exp(-k eps) P(no label-1 record | n1=0) (group privacy). Tested empirically in consistency_sim3.py as an implementation check.
- T-02 AUROC invariance: exact for the fixed naive Bayes score; population-level for unpenalised LR on model-generated data (prior and class weights change only the intercept; Prentice and Pyke 1979, verify); broken by L2 penalty, finite synthetic samples, single-class fallback and RF.

### Checklist A: minimum for a credible preprint
- [ ] A1 Paper 4 noise traced, or all CKD numbers from the common pipeline (D-10)
- [ ] A2 Analytic MST numbers removed (D-13)
- [ ] A3 Allocation-utility comparisons reported descriptively (I-01)
- [ ] A4 Related work: DP naive Bayes; consistency post-processing; post-processing bias (I-03)
- [ ] A5 Exact quadrature replaces the heuristic approximation (I-18)
- [ ] A6 Phase 1 v3 on six datasets with real configuration, negative findings included
- [ ] A7 Presence/loss proposition T-01 with proof
- [ ] A8 Wording fixes I-06 to I-10; AI statement; one title everywhere
- [ ] A9 New Zenodo version with code, configs and provenance
- [ ] A10 Every number in the paper regenerated by script from saved outputs

### Checklist B: additional for a journal submission
- [ ] B1 Phase 2 six-arm decomposition with non-private baselines (D-05), E4 and class-share 0.20 arms
- [ ] B2 20 repeated splits; corrected resampled t; primary contrasts as pre-specified (D-04, D-06, D-09)
- [ ] B3 Unweighted LR primary for Brier and calibration; AUPRC; minority precision and recall
- [ ] B4 Feature-row projection estimator and fallback frequencies (D-11)
- [ ] B5 MST/AIM only with documented accounting (I-19)
- [ ] B6 Systematic literature search with documented queries
- [ ] B7 Manuscript rewritten in the author's own words; venue chosen

## Update 2026-12-08 (2)

### Status changes
- I-05 CLOSED at source level: paper4 synthesis.py (unchanged since 6a12425) and run_allocations.py call diffprivlib Laplace(epsilon=budget, sensitivity=2) with correct per-allocation budgets; logs bind runs to commits and record diffprivlib 0.6.6, NumPy 2.5.4. Commit-level check in audit_paper4_trace2.txt. D-10 stands: every CKD number in the paper comes from the common pipeline.
- I-19 RESOLVED for the preprint: no MST/AIM results exist (local runs blocked by Application Control; Colab smoke never completed). The Colab runner's accounting runs MST/AIM at add/remove (eps/2, delta/(1+exp(eps/2))), which gives replace-one (eps, delta) for the whole mechanism by approximate-DP group privacy. Analytic MST section removed from the preprint (D-13); MST/AIM deferred to the journal version.
- I-08: PrivBayes was run in Paper 4 with unaudited accounting; it is not part of Paper B. Sentence removed.
- CKD 25% count: read from saved common-pipeline results by the updated extractor (phase1_config_extract.txt); v3 rerun.

### Theory
- T-03 (replaces T-01 as the reported result): for any eps-DP synthesizer under replace-one adjacency, q_{k+1} >= max(exp(-eps) q_k, 1 - exp(eps)(1 - q_k)) with q_0 >= 1 - beta. eps=1, beta=0.05: 0.8641, 0.6305, 0.2320 for k = 1, 2, 3 (group bound: 0.349, 0.129, 0.047). Attained by a count-based mechanism. This is group privacy of the eps-DP tradeoff function (Dong, Roth and Su 2022, Sec. 2.5) applied to class presence; credited, not claimed as new. Under (eps, delta)-DP each step loses delta.
- Simulation checks of DP constraints are necessary conditions with Monte Carlo tolerance, not proofs.

### Results (actual, consistency_sim3_log.txt; smallest eligible fraction, allocation A, s=0.5)
- R-09 eps=1: pooling (E3) raises minority omission on 6/6 datasets (CKD 0.182 -> 0.221; cervical 0.235 -> 0.286); E4 on 5/6 (liver 0.144 -> 0.129 is the exception). E3 count RMSE worse than E0 on 3/6.
- R-10 eps=4: E3 and E4 lower minority omission on 6/6 (CKD 0.107 -> 0.050 / 0.037).
- R-11 Class share 0.20 (E0): lower count RMSE on 6/6 at eps 1 and 4; lower minority omission on 5/6 at eps=1 (cervical 0.237 vs 0.235) and 6/6 at eps=4. With share 0.20, E4 lowers omission further on 6/6 at eps=1. Class-count result only; per-feature budget falls 12-18%; utility untested (Phase 2).
- R-12 Stress cells at eps=1: omission probability nearly flat across 0-3 label-1 records (CKD E0: 0.25, 0.25, 0.23, 0.23), far above the DP limit; flatness comes from budget splitting.
- R-13 Posterior means never omit (negative control). Exploratory v3 ranking agrees with the pre-specified selection (E4).
- R-14 Exact quadrature validation and pipeline comparison: phase1_finalize_log.txt.

### Checklist A progress
- [x] A1 (D-10; trace complete)
- [x] A2 decision (removal applied during manuscript revision)
- [ ] A3, A4, A8 manuscript revision
- [x] A5 quadrature implemented and validated (see R-14); manuscript update pending
- [x] A6 v3 complete with real configuration
- [x] A7 T-03 derived, verified, attainability shown
- [ ] A9 release, A10 number regeneration and compile

## Update 2026-12-08 (3): manuscript revision for the preprint

- I-23 FIXED: phase1_finalize quadrature test divided by Monte Carlo standard errors near zero (probabilities ~1e-300), giving an absurd z and a false FAIL. Tolerance now 4.5 x (SE + 2.5e-5); preprint_values.py reports agreement within 4 SE + 1e-4. Largest single-class difference before the fix was 0.0017.
- I-05 CLOSED at commit level: sensitivity=2 at d3efcdc, b5dc7de, 64cc12f and 986cb9f; diffprivlib Laplace scale = sensitivity / (epsilon - log(1 - delta)) (audit_paper4_trace2.txt).
- Pipeline vs exact single-class counts: largest z = 2.81 (cervical cancer, B); Bonferroni-adjusted p about 0.09 over 18 comparisons; reported in the paper.
- CKD 25% count: minority 22 from two saved common-pipeline files; n = 60 assumed from 240 x 0.25; checked against the saved pipeline predictions in preprint_values_log.txt [b]. Does not affect any number in the paper (smallest fractions only, plus pooled totals in Table 2).
- Manuscript rewritten (paperB.tex): CKD from the common pipeline only; MST and PrivBayes results removed (mentioned only in related work and limitations); paired allocation-utility claims, RF table, missingness and Paper 4 robustness sections removed; quadrature replaces the heuristic; Proposition 2 (presence limit) credited to group privacy for f-DP; negative findings in Results and Abstract; downstream results descriptive only.
- All result numbers come from macros in tables/values_phase1.tex and tables/values_preprint.tex, generated from saved outputs; literal numbers listed in results/manuscript_literals.txt for review.

### Checklist A
- [x] A1 [x] A2 [x] A3 [x] A4 [x] A5 [x] A6 [x] A7 [x] A8 (pending PDF inspection)
- [ ] A9 release v1.1.0 and Zenodo version
- [ ] A10 compile and full PDF inspection

### Journal extension (Checklist B, unchanged; not a preprint blocker)
Phase 2 downstream decomposition with non-private baselines; repeated splits; unweighted calibration; feature-row consistency; feature cost of a class share of 0.2; MST/AIM with the documented replace-one conversion; systematic literature search.
