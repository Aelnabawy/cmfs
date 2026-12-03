# CTMFS v0.2.1 (formerly CMFS)

Code accompanying the revised manuscript. The framework is renamed CTMFS (causal tiered mediation feature selection); the repository and package keep the name `cmfs`. All v0.2.0 analyses are unchanged; this release adds:

- **Bayesian selection variant** (`benchmark/bayes_select.py`, `PRESPECIFICATION_BAYES.md`): features ranked by the posterior probability of mediated slowing; pre-specified and recommended, with simulation and real-data evaluation against all methods.
- **Bayesian sensitivity analysis** (`benchmark/bayes_mediation.py`): conjugate Bayesian mediation of the key mediators under two priors, and a tier-graph check.
- **Fair comparison** (`benchmark/fair_compare.py`, `PRESPECIFICATION.md`): nested design selection, two pre-specified design ensembles and all methods on identical folds.
- **Reference classifiers** (`benchmark/reference_classifiers.py`): ridge, random forest and gradient boosting on all features.
- **Validation** (`benchmark/`): leave-pair-out and .632+ bootstrap for all methods, a permutation test of the full selection procedure, nested design selection, imputation sensitivity and a 10-fold comparison; long runs resume after interruption.
- **Benchmarking** (`benchmark/`): ablation, parameter sensitivity, paired comparisons, PR-AUC, runtime, penalty strength and the benchmark overview figure.
- **Tier-index comparison** (`latent/`): LDA against PCA, PLS, a mediation-optimised index, autoencoders and VAEs.
- **Figures**: scripts for the hemisphere figure, the methodology icon figure and the framework overview (licensed BioRender assets not redistributed); updated colours for the results figures.
- **Reproducibility**: README section documenting every random seed; pinned versions for torch and openpyxl.

## Analyses added for the submitted article

- **Pre-specification files** (`prespecifications/`): the eleven analysis plans, each written and time-stamped before its analysis was run.
- **Sensitivity analyses** (`benchmark/limitations.py`, `hemisphere_test.py`, `curation.py`, `severity_adjusted.py`, `prevalence.py`, `fdr.py`, `reviewer_r456.py`, `minimal.py`): held-out effect sizes, gait asymmetry, unmeasured confounding, tier order, curation, stroke severity, realistic prevalence, false discovery rate, power, complete cases and panel size (Tables S18 and S19).
- **Added baselines** (`benchmark/baselines.py`, `mb_baselines.py`): stability selection, model-X knockoffs, HITON-MB and MMMB (Table S11).
- **Misspecified simulation** (`benchmark/misspec_sim.py`): threshold and age-modified mediation (Table S10).
- **Robustness stress test** (`benchmark/robustness_stress.py`): tie rules, leave-one-out and bootstrap checks of the robustness ranking (Table S2).
- **Fix**: `benchmark/collect_sim_methods.py` now builds `sim_all_methods.pkl`, the input of `robust_causal_assoc.py`, which v0.2.0 read without creating; it reproduces the published association (Spearman rho = 0.85, exact p = 0.025).
- **Removed**: the three diabetes cohorts (GE-79, GE-75, GE-71), which the article no longer uses as external validation.
- **Portability**: `configure_paths.py` now also rewrites the remaining working-folder paths and creates the output subfolders; the README maps every reported table and figure to its script.
- **Citation**: `CITATION.cff` and the README list the four authors and the submitted title.
- **Reproducibility from public data**: `download_cves.py` fetches `subjects.csv` and the step file of every walking test from PhysioNet, including the second recordings that v0.2.0's instructions omitted (without them two participants were lost). The derived inputs the analyses need, the walking-test gait summaries and the data dictionary with the authors' category annotations used by the knowledge-based curation, are now included in `data_derived/` and installed by `configure_paths.py`.
- **Verified in a clean folder**: starting from the PhysioNet downloads only, the joint hemisphere test, the severity-adjusted analysis and the robustness-causality association reproduce the published outputs exactly (68 participants; right-minus-left total slowing -0.208 m/s; Spearman rho = 0.85, exact p = 0.025).
