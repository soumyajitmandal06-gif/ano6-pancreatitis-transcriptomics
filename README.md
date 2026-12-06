# Ano6 (TMEM16F) Single-Cell Transcriptomics & Biophysical Modeling in Pancreatitis

Multi-stage computational study of Anoctamin 6 (*Ano6* / TMEM16F) in acute pancreatitis, combining lineage-guided ambient RNA decontamination (`DecontX`), mouse-level pseudobulk DE triangulation (`edgeR`, `limma-voom`, `DESeq2`), non-circular ADM trajectory modeling, covariate-adjusted `HC3` partial regression, 97-sample NCBI GEO replication, AlphaFold v6 atomic auditing (`Q6P9J9`), and 48-hour `RK45` biophysical ODE simulations.

## Repository Layout
- `murine_arm/scripts/`: Finalized Stage 1–5 pipeline, ODE sensitivity audit, and figure generation.
- `murine_arm/results/`: Lightweight summary CSV/TSV tables (<5 MB).
- `murine_arm/legacy_exploratory/`: Archived early exploratory QC/GRN/CellOracle scripts.
- `human_arm/`: Option B human pancreatic translation arm (in progress).
- `scripts/download_public_data.py` & `DATA_MANIFEST.md`: Reproducible Tier 3 raw data manifest and fetcher.
