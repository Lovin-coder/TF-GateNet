# TF-GateNet Publication Repository

This repository is the minimal publication release accompanying the manuscript **“TF-GateNet: An Interpretable and Biologically Guided Framework for Primary–Metastatic State Prediction from Somatic Genomic Alterations”**.

It contains the core model code, dataset-processing utilities, training code, interpretability utilities, selected paper-level configuration files, and finalized supplementary tables required for reviewer-facing inspection and publication archiving.

## Scope of This Release

This release is intentionally minimal. It includes:

- core source code for model definition, training, and interpretation
- selected configuration files used for the paper-level experiments
- finalized supplementary tables in CSV/XLSX form

This release does **not** include:

- restricted or third-party raw biomedical data
- large intermediate experiment outputs
- training logs
- model checkpoints or weights
- historical experiment snapshots
- plotting scripts that are maintained outside this repository

## Repository Structure

- `run_me.py` — primary entry script
- `src/model/` — core TF-GateNet model implementation
- `src/data/` — dataset wrappers and preprocessing utilities
- `src/train/` — training logic
- `src/utils/` — utility modules, including interpretability-related helpers
- `src/config/` — selected configuration files for the publication release
- `supplementary/` — finalized supplementary tables

## Environment

A conda environment specification is provided in:

- `environment.yml`

If needed, additional historical environment notes are preserved separately, but `environment.yml` should be treated as the main environment file for this publication release.

## Data Availability

This repository does not redistribute restricted source data obtained from third-party resources. Raw or partially processed source data may be subject to the access terms, licensing conditions, or redistribution restrictions of the original providers. Users should obtain such data directly from the corresponding third-party resources and process them in accordance with the original terms of use.

## Supplementary Materials

The `supplementary/` directory contains the finalized reviewer-facing supplementary tables, including:

- `Supplementary_Tables.xlsx`
- `table_s1_internal_seedwise.csv`
- `table_s2_internal_stats.csv`
- `table_s3_ablation_seedwise.csv`
- `table_s4_ablation_stats.csv`
- `table_s5_external_seedwise.csv`
- `table_s6_external_stats.csv`
- `table_s7_interpretability_rankings.csv`

## Note

This repository is a publication-oriented minimal release rather than a full historical project snapshot.
