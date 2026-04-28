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

This repository does not redistribute restricted source data obtained from third-party resources. Raw or partially processed source data may be subject to the access terms, licensing conditions, or redistribution restrictions of the original providers. The publication release of the code, selected configuration files, environment specifications, and reviewer-facing supplementary tables is publicly available on GitHub at [Lovin-coder/TF-GateNet](https://github.com/Lovin-coder/TF-GateNet) and archived in Zenodo at [10.5281/zenodo.19843641](https://doi.org/10.5281/zenodo.19843641). Users should obtain any restricted source datasets directly from the corresponding public resources and process them in accordance with the original terms of use.

## Public-Domain Cohort Sources

This publication repository does not redistribute restricted raw or sample-level processed training data. The study used public-domain or third-party-accessible cohort resources as listed below.

### Internal prostate cohort
The internal prostate cohort followed the curated prostate dataset used in the P-NET study. This repository does not redistribute that dataset as a standalone sample-level training table.

### Internal breast cohort
The internal breast cohort was assembled from the following cBioPortal studies with matched somatic mutation and copy-number profiles:

- [BRCA IGR 2015](https://www.cbioportal.org/study/summary?id=brcaigr2015) (study ID: `brca_igr_2015`)
- [Metastatic Breast Cancer Project (Wagle et al., 2017)](https://www.cbioportal.org/study/summary?id=brcambcprojectwagle2017) (study ID: `brca_mbcproject_wagle_2017`)
- [Metastatic Breast Cancer Project 2022](https://www.cbioportal.org/study/summary?id=brcambcproject2022) (study ID: `brca_mbcproject_2022`)
- [Breast Invasive Carcinoma (TCGA PanCancer Atlas, 2018)](https://www.cbioportal.org/study/summary?id=brcatcgapancanatlas2018) (study ID: `brca_tcga_pan_can_atlas_2018`)

### External prostate validation cohorts
The external prostate validation setting used two cBioPortal studies:
- [Prostate Adenocarcinoma (TCGA PanCancer Atlas)](https://www.cbioportal.org/study/summary?id=prad_tcga_pan_can_atlas_2018)
- [Prostate Adenocarcinoma, SU2C/PCF Dream Team (2015)](https://www.cbioportal.org/study/summary?id=prad_su2c_2015)

These data remain subject to the access terms and redistribution conditions of the original providers. Users should obtain the source datasets directly from the corresponding public resources and process them in accordance with the original terms of use.

## Supplementary Materials

The `supplementary/` directory contains the finalized reviewer-facing supplementary tables for the Biomolecules submission release.

- `Supplementary_Tables.xlsx` — integrated workbook consolidating Supplementary Tables S1–S7
- `table_s1_internal_seedwise.csv` — Supplementary Table S1
- `table_s2_internal_stats.csv` — Supplementary Table S2
- `table_s3_ablation_seedwise.csv` — Supplementary Table S3
- `table_s4_ablation_stats.csv` — Supplementary Table S4
- `table_s5_external_seedwise.csv` — Supplementary Table S5
- `table_s6_external_stats.csv` — Supplementary Table S6
- `table_s7_interpretability_rankings.csv` — Supplementary Table S7

The integrated Excel workbook is intended for reviewer-facing reading and manuscript alignment, whereas the CSV files remain the primary machine-readable source tables for downstream inspection and reuse.

## Release and Archival Record

This repository serves as the public code-and-tables release for the TF-GateNet manuscript. The GitHub repository is the primary public access point for the publication release, whereas the Zenodo record provides the archived, citable snapshot associated with the submission version. When referring to the fixed submission release, please cite the Zenodo DOI ([10.5281/zenodo.19843641](https://doi.org/10.5281/zenodo.19843641)); when checking the latest public repository state, please refer to GitHub ([Lovin-coder/TF-GateNet](https://github.com/Lovin-coder/TF-GateNet)).

## Note

This repository is a publication-oriented minimal release rather than a full historical project snapshot.
