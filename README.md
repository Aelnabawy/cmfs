# CTMFS: Causal Tiered Mediation Feature Selection (v0.2.1)

CTMFS (causal tiered mediation feature selection) was released as CMFS up to version 0.2.0; the repository and the Python package keep the name `cmfs`.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code for *"CTMFS: Causal tiered mediation feature selection for robust discovery of hemisphere-specific biomarkers using cerebral vasoregulation, cognition and gait post-stroke features"* (submitted to *Knowledge-Based Systems*, 2026).
Every result in the paper can be regenerated from the scripts below.

## Contents

| Folder | What it holds |
|---|---|
| `cmfs/` | The CTMFS library (tier specification, mediated-effect scoring, cross-fitted transformations, role grading, reporting) and the command-line runner `run_cves.py` |
| `analysis/` | Scripts behind every reported analysis (mapped to paper sections below) |
| `figures/` | Scripts that draw the figures |
| `simulation/` | The simulation study and its summary |
| `benchmark/` | Ablation, parameter sensitivity, paired comparisons, PR-AUC and runtime |
| `data_derived/` | Derived CVES inputs: the walking-test gait summaries and the annotated data dictionary (Open Data Commons Attribution License) |
| `prespecifications/` | The analysis plans written before each pre-specified analysis was run, with their time stamps |
| `download_cves.py` | Downloads the CVES files the analyses need from PhysioNet |
| `configure_paths.py` | Points all scripts at your own data and output folders |

## Reproducibility

Every source of randomness is seeded, so repeated runs give identical results on the same software versions:

| Source | Seed |
|---|---|
| Main cross-validation (5 folds x 10 repeats) | `RepeatedStratifiedKFold(random_state=987654321)` |
| Inner cross-fitting of tier indices | `StratifiedKFold(shuffle=True, random_state=0)` |
| Bootstraps, permutations and paretic-foot assignment of controls | `numpy.random.default_rng` with fixed constants in each script |
| Random forests and mutual information (mRMR) | `random_state=0` |
| Simulation study | seed 1000 + replicate number |
| Autoencoder and VAE indices (`latent/`) | `torch.manual_seed`, ensembles of 8 fixed seeds |

Ridge, LDA, PLS, logistic regression and linear SVM involve no randomness. Running `analysis/tier_mediation.py` twice gives byte-identical output. Across different machines or library versions, floating-point differences can change the last digits; use the versions pinned in `requirements.txt` to reproduce the published numbers exactly.

## Installation

Tested with Python 3.12.3. Create a virtual environment and install the pinned versions:

    python -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## Data

No data are included in this repository. Download each dataset from its original source:

| Dataset | Source |
|---|---|
| CVES (Cerebral Vasoregulation in Elderly with Stroke) | PhysioNet (open access, Open Data Commons Attribution License v1.0), DOI 10.13026/C2DW96 — https://physionet.org/content/cves/1.0.0/ |
| NHANES 1999–2002 and 2011–2014 | US Centers for Disease Control and Prevention — https://wwwn.cdc.gov/nchs/nhanes/ |
| Gait in neurodegenerative disease | PhysioNet — https://physionet.org/content/gaitndd/1.0.0/ |
| Gait in Parkinson's disease | PhysioNet — https://physionet.org/content/gaitpdb/1.0.0/ |
| Subacute stroke gait (Skvortsov, 2024) | Mendeley Data, DOI 10.17632/szmfkhyjpd.1 |

From CVES (PhysioNet) you need `subjects.csv` (in your data folder) and the step file of every walking test (in `analysis/Steps/`); `python download_cves.py --data /path/to/cves` downloads both. The two derived inputs are included in `data_derived/` and copied to your data folder by `configure_paths.py`: `Gait_Steps_Features.csv` (one row per walking test) and the CVES data dictionary with the authors' category annotations, which the knowledge-based curation reads (see `data_derived/README.md`).

Then point every script at your folders (run once after downloading):

    python configure_paths.py --data /path/to/cves --external /path/to/external --out /path/to/results

## Reproducing the paper

Run `analysis/clean_gait_steps.py` first: the other analyses read the cleaned gait file it writes. Run from inside `analysis/` (scripts load the data preparation in `prep89.py`, `pipe.py` and `gait_four.py` themselves). Random seeds are fixed in every script. `robust_causal_assoc.py` and `robustness_stress.py` also read the article's Table S2 (`Table_S2_Method_robustness_comparison.xlsx`, from the supplementary material); place it in the `supplementary/` subfolder of your output folder. Long runs (simulations, permutation test, validation) save their progress and resume when restarted.

| Script | Paper section | Output |
|---|---|---|
| `clean_gait_steps.py` | 4.1 | Robust per-foot gait features with quality flags |
| `prep89.py`, `pipe.py`, `gait_four.py`, `four_designs.py` | 3.1–3.2, 4.1 | Curated candidates, confounders, side-specific tiers |
| `multi_tier.py` | 5.1 | Single-, double- and triple-tier designs (Table S1) |
| `causal_pvalues.py` | 5.2 | Single-feature mediated effects with 95% intervals |
| `split_confirm_std.py` | 5.2 | Split-half replication (Table S7) |
| `tier_mediation.py` | 5.3 | Mediation through the transformed tiers (Table S6) |
| `comparison.py`, `unbiased_internal.py` | 5.4 | Internal method comparison (Table S3) |
| `robustness.py` | 5.4 | Robustness benchmark with planted decoys (Figure 7, Table S2) |
| `ext_compare.py`, `unbiased_external.py`, `reliability2.py` | 5.6 | External validation and feature reliability (Table S4) |
| `neighbours.py` | 5.7 | Hemisphere-specific approaches and lateralisation claims |
| `clinical.py` | 5.7 | Accuracy at threshold, likelihood ratios, calibration, decision curves (Table S8) |
| `tripod_data.py`, `tripod_model.py` | 4.1, Table S9 | Participant flow and characteristics, missing data, fairness, full model specification |
| `../simulation/sim_study.py <scenario> 200` | 5.4 | One simulation scenario (`n16_40`, `n50_50`, `n150_150`, `weak_50`, `strongU_50`, `order_50`) |
| `../simulation/summarise_simulation.py` | 5.4 | Simulation tables (Table 8, Table S10) and Figure S7 |
| `../benchmark/real_extras.py`, `../benchmark/sim_extras.py`, `../benchmark/summarise_extras.py` | 3.8, 5.5 | Ablation, parameter sensitivity, paired AUC differences, PR-AUC and runtime (Table S11) |
| `../benchmark/alpha_check.py`, `../benchmark/forced_c.py` | 5.7 | Effect of penalty strength on AUC and calibration (Table S11) |
| `../benchmark/benchmark_overview.py` | 5.5 | Benchmark overview (Figure 8), ablation chart (Figure S6) and the at-a-glance table (Table 9) |
| `../benchmark/validation_tenfold.py`, `../benchmark/validation_leave_pair_out.py` | 3.5, 5.1 | Validation schemes: 10-fold x 5 and leave-pair-out cross-validation (Table S13) |
| `../benchmark/fair_compare.py`, `../benchmark/summarise_fair.py` (see `prespecifications/PRESPECIFICATION.md`) | 3.8, 5.5 | Fair comparison: nested design selection, pre-specified ensembles and all methods on the same folds (Table 11, Table S14, Figure 9C) |
| `../benchmark/validation4.py` | 3.8, 5.5 | Nested design selection, .632+ bootstrap and imputation sensitivity of the best designs (Table S14) |
| `../benchmark/compete_resumable.py`, `../benchmark/perm_resumable.py` | 3.8, 5.5 | Leave-pair-out and .632+ for all methods; permutation test of the full procedure (Table S15); both resume after interruption |
| `../benchmark/reference_classifiers.py` | 3.8, 5.5 | Reference classifiers using all features without selection (ridge, random forest, gradient boosting) on the fair-comparison folds (Table 11, Table S14) |
| `../benchmark/robust_causal_assoc.py` | 3.7, 5.4, 6 | Exploratory robustness-causality association across the seven methods (Table S2) |
| `../benchmark/associations.py` (see `prespecifications/PRESPECIFICATION_ASSOCIATIONS.md`) | 3.7, 5.4, 6 | Four pre-specified exploratory associations: accuracy, redundancy, external replicability, design-level mediation (Table S2) |
| `../benchmark/bayes_mediation.py` | 3.6, 5.2, 5.3 | Bayesian sensitivity analysis: conjugate Bayesian mediation of the key mediators under two priors, and the BIC-weighted tier graph (Table S16) |
| `../benchmark/bayes_select.py`, `../benchmark/bayes_sim.py`, `../benchmark/bayes_sim_all.py`, `../benchmark/bayes_real.py` (see `prespecifications/PRESPECIFICATION_BAYES.md`) | 3.8, 5.5 | Bayesian selection variant: posterior probability of mediated slowing; simulation and real-data evaluation (Table S17) |
| `../benchmark/collect_sim_methods.py` | 5.4 | Combines the results of `bayes_sim.py` and `bayes_sim_all.py` (all methods on the same 200 simulated datasets per size) into `sim_all_methods.pkl`, the input of the next two scripts; run it after those two |
| `../benchmark/robustness_stress.py` | 5.4 | Stress test of the robustness ranking and of the robustness-causality association (Table S2, sheet "Robustness of the ranking") |
| `../benchmark/minimal.py` (see `prespecifications/PRESPECIFICATION_MINIMAL.md`) | 3.6, 5.2 | Panel-size check (Table S18) |
| `../benchmark/limitations.py` (see `prespecifications/PRESPECIFICATION_LIMITATIONS.md`) | 3.6, 5.2, 6.3 | Held-out effect sizes, gait asymmetry, unmeasured-confounding thresholds, tier order and sample size (Table S19) |
| `../benchmark/hemisphere_test.py` (see `prespecifications/PRESPECIFICATION_HEMISPHERE.md`) | 5.2 | Joint test of the hemisphere contrasts in total and mediated slowing (Table S19) |
| `../benchmark/curation.py` (see `prespecifications/PRESPECIFICATION_CURATION.md`) | 3.6, 5.2 | Curation sensitivity: WTAR, IADL and depression scenarios (Table S19) |
| `../benchmark/prevalence.py`, `../benchmark/fdr.py` (see `prespecifications/PRESPECIFICATION_PREVALENCE_FDR.md`; run `curation.py` first) | 5.2, 5.7 | Predictive values and net benefit at a realistic prevalence; false discovery rate of the mediated effects (Table S19) |
| `../benchmark/severity_adjusted.py`, `../benchmark/reviewer_r456.py` (see `prespecifications/PRESPECIFICATION_REVIEWER.md`; run `curation.py`, `limitations.py` and `minimal.py` first) | 5.2, 6.3 | Severity (NIHSS) adjustment, sample size, Bayesian false discovery rate and complete cases (Table S19) |
| `../benchmark/baselines.py`, `../benchmark/mb_baselines.py` (see `prespecifications/PRESPECIFICATION_REVIEWER.md` and `PRESPECIFICATION_MB.md`) | 3.7, 5.4 | Added baselines: stability selection, model-X knockoffs, HITON-MB and MMMB (Table S11) |
| `../benchmark/misspec_sim.py` (see `prespecifications/PRESPECIFICATION_MISSPEC.md`) | 5.4 | Misspecified simulation: threshold and age-modified mediation (Table S10) |

Figures: `figures/fig_hemispheres.py` with `enhance_brain.py` (Figure 2), `fig_methodology_icons.py` with `prepare_icons.py` (Figure 3), `fig_framework.py` (Figure 4), `fig_results_lr.py` (Figures 5 and 6), `fig_reliability.py` (Figure 9), `fig_clinical.py` (Figure S8), `fig_explainable.py` (Figure S1) and `fig_skv.py` (Figure S3); Figure 7 is drawn by `robustness.py`, Figure 8 by `benchmark_overview.py` and Figure S7 by `summarise_simulation.py`. Figure 1 was drawn by the authors. The BioRender brain and the icons in Figures 2 and 3 are licensed for publication only and are not redistributed here; place your own copies in `figures/assets/` to redraw these two figures. `fig_tier_method.py` draws an earlier version of Figure 3.

`causal_pvalues.py` also computes p-values; the paper reports intervals only.

## Running CTMFS on new data

`cmfs/run_cves.py` shows the full pipeline on CVES; the library functions in `cmfs/` accept any tiered feature matrix with an exposure, an outcome and confounders.

## Citing

If you use CTMFS, please cite the article and the software version you used (see `CITATION.cff`; GitHub shows a "Cite this repository" button):

    @article{elnabawy2026ctmfs,
      author  = {El-Nabawy, Ala'a and Hu, Shanfeng and Alshabrawy, Ossama and Aslam, Nauman},
      title   = {{CTMFS}: Causal tiered mediation feature selection for robust discovery of hemisphere-specific biomarkers using cerebral vasoregulation, cognition and gait post-stroke features},
      year    = {2026},
      note    = {Submitted to Knowledge-Based Systems}
    }

    @software{elnabawy2026ctmfs_code,
      author  = {El-Nabawy, Ala'a},
      title   = {{CTMFS}: Causal tiered mediation feature selection},
      version = {0.2.1},
      year    = {2026},
      url     = {https://github.com/Aelnabawy/cmfs}
    }

## Licence

Released under the MIT licence; see `LICENSE`.
