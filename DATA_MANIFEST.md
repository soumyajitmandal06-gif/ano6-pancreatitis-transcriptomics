# Data Manifest (3-Tier Storage Architecture)

## Tier 1: Code & Lightweight Metadata (This Private GitHub Repo)
- `murine_arm/scripts/`: Canonical Stage 1–5 R/Python scripts, ODE sensitivity audit, and 600-DPI figure generator.
- `murine_arm/legacy_exploratory/`: Early SoupX/Seurat/GRNBoost2/CellOracle exploratory scripts preserved for provenance.
- `murine_arm/results/`: Small summary CSV/TSV tables (<5 MB) and `kb-python` run metadata JSONs.
- `human_arm/`: Upcoming Option B human pancreatic translation arm.

## Tier 2: Heavy Intermediates & Reports (Google Drive / Zenodo at Submission)
- `Pancreas_WT_CER_Final.rds`, `pancreas_decontx_lineage_clean.rds`, `acinar_decontx_clean.h5ad`
- `mm10__refseq-r80__500bp_up_and_100bp_down_tss.mc9nr.genes_vs_motifs.rankings.feather` (1.12 GB, Aerts Lab cisTarget)
- `Ano6_Acute_Pancreatitis_Final_Report_Corrected.docx` and 600-DPI figure backups (`figures/*.png`, `figures/*.pdf`)

## Tier 3: Public Raw Inputs (Re-fetchable via `scripts/download_public_data.py`)
| Dataset / Resource | Accession / ID | Source | Role |
|---|---|---|---|
| Murine AP scRNA-seq (Discovery) | `GSE188819` | NCBI GEO | WT (`WT_36`, `WT_88`) vs. CER (`CER_89`, `CER_90`), 32,830 cells |
| Murine AP Microarray Cohort 1 | `GSE109227` (`GPL6246`) | NCBI GEO | WT Saline (n=5) vs. WT Caerulein AP (n=6) |
| Murine AP Time-Course Cohort 2 | `GSE65146` (`GPL6246`) | NCBI GEO | 44 WT time-course arrays (00h to Day 14) |
| Murine AP Microarray Cohort 3 | `GSE3644` (`GPL339`) | NCBI GEO | WT Saline (n=3) vs. WT Caerulein AP (n=3) |
| Canonical Murine Ano6 3D Model | `AF-Q6P9J9-F1` (v6) | EMBL-EBI AlphaFold DB | 911-AA pLDDT & 10 Å Cα packing audit |
