# Dual-Species Transcriptomic & Structural Analysis of *ANO6* (TMEM16F) in Pancreatic Acinar Injury and Acinar-to-Ductal Metaplasia (ADM)

A forensically audited, dual-species computational study investigating the Ca²⁺-activated phospholipid scramblase **ANO6 (TMEM16F)** across murine acute pancreatitis and human pancreatic acinar-to-ductal metaplasia (ADM), combining single-cell RNA-seq, ambient-RNA & zymogen-compositional benchmarking, donor-matched pseudobulk inference, multi-cohort bulk meta-analysis, AlphaFold v6 structural geometry, and steady-state ODE flux modeling.

## Key Findings at a Glance

| Analysis Arm | Cohorts & Scale | Primary Audited Finding |
| :--- | :--- | :--- |
| **Murine Acute Pancreatitis (`GSE188819`)** | 32,830 pancreatic cells (WT vs. caerulein) | Selective transcriptional induction of *Ano6* above TMM (`edgeR` QLF `log2FC = +0.968`, `P = 0.0454`; UMI-adjusted `OR = 2.12×`, `P = 0.0148`; 9.03× per-cell CP1K; 18.5× 10-decile ADM wave; *Ano6* vs. *Klf6* R² = 0.869, P = 8.54 × 10⁻⁵). |
| **Murine 48 h Steady-State `RK45` ODE** | 24-regime 2D parameter sweep | Dual mRNA + MAPK/ERK `Ser-157` PTM synergy yields **17.9-fold** scramblase flux amplification (AUC `6.08` vs. `0.34` mRNA-only and `2.21` PTM-only; 24-regime range `5.10×–20.17×`, median `15.68×`). |
| **Human scRNA-seq (3 Independent Cohorts)** | **20,667 verified immune/stroma-free acinar cells across 18 donors** (`GSE212966`, `GSE229413`, `GSE155698`) | Digestive zymogens drop from **66.6%** (Mature) → **46.6%** (ADM) → **0.7%** (Ductal), inflating naive raw CPM. Under rigorous benchmarking, *ANO6* doubles in expressing-cell recruitment (**14.1% → 27.8%**, `+12.42 pp`, LODO `[+10.41, +13.08]`, `15/18` donors, `P = 5.03 × 10⁻⁴`) and rises **2.13×** in raw UMI/cell (`+1.091 log2`, `P = 0.0312`), while remaining constitutively maintained under TMM (`−0.393 log2`, `P = 0.068`; calibrated against housekeeping *PPIA* `+0.070 log2`, `P = 0.70`). |
| **Human Rewired Kinase Gating** | 18 matched donors (`D8–D9` vs. `D0–D1`) | Human kinases matching *ANO6*'s rewired `Ser-155/156` loop surge strongly **above strict TMM**: ***PRKCA*** (`+1.495 log2`, `2.82×`, `13/18`, `P = 0.00123`; detection `1.3% → 14.5%`) and ***CAMK2D*** (`+0.374 log2`, `1.30×`, `13/18`, `P = 0.00152`; detection `4.0% → 22.8%`), whereas mouse-pathway ***MAPK1*** drops (`−0.390 log2`, `P = 0.0084`). |
| **Confounder-Adjusted Human Circuit & Pathways** | 20,667 cells (Zymogen + NonZym UMI + MT% + Prolif + UPR + Donor HC3 meta) | `ADM → ANO6` replicates with zero heterogeneity (`Meta β = +0.0290`, `Z = 3.51`, `FDR = 0.0044`, `I² = 0.0%`); `ANO6 → EGR1` (`P = 0.0265`) and `ANO6 → SOX9` (`P = 0.0460`) remain positive while late keratins (`KRT19`, `KRT8`, `SPP1`) are null (`P = 0.19–0.36`). **`NF-κB Inflammation`** is the #1 pathway enriched in `ANO6+` vs. `ANO6−` acinar cells (`Z = 7.12`, `FDR = 8.55 × 10⁻¹²`, `I² = 0.0%`). |
| **Human TME & 5-Cohort Bulk Meta-Analysis** | `n = 8–10` TME donors + **N = 306** non-overlapping bulk pancreas samples (`303` Ctrl/PDAC + `3` CP) | Broad *ANO6* expression in CAFs (`+0.445 log2`), Myeloid (`−0.102`), and Endothelial (`−0.105`) compartments (only Lymphoid significantly lower: `−1.064 log2`, `q = 0.047`) explains bulk-tissue masking across 5 non-overlapping GEO cohorts (`GSE15471`, `GSE62452`, `GSE71989`, `GSE91035`, `GSE143754`; duplicate `GSE28735` excluded; pooled random-effects Hedges' `g = +0.212`, 95% CI `[−0.015, +0.439]`, `P = 0.068`, `I² = 0.0%`). |
| **AlphaFold v6 Structural Rewiring** | Mouse `Q6P9J9` (911 AA) vs. Human `Q4KMQ2` (910 AA) | Conserved disordered N-terminal loop geometry (~29–30 Å min Cα to Ca²⁺-binding site; ~35–38 Å to SCRD 525–559) with kinase-motif rewiring from mouse MAPK/ERK **`Ser-157`** (`KTRSPFG`, `34.53 Å` / `29.64 Å`) to human CaMKII/PKA/PKC **`Ser-155/Ser-156`** (`37.91/36.75 Å` SCRD; `30.26/29.21 Å` Ca²⁺-site). |

## Repository Structure

```text
ano6-pancreatitis-transcriptomics/
├── scripts/                      # Murine Arm (GSE188819) scRNA-seq, DecontX, HC3 & 48h RK45 ODE scripts
├── results/                      # Audited murine summary tables
├── human_arm/
│   ├── scripts/                  # Step 1–13 forensically audited human scRNA-seq, bulk, AlphaFold & figure pipeline
│   ├── results/
│   │   ├── audit_patches/        # GSE212966 lineage patch & per-donor replication tables
│   │   ├── bulk_meta/            # 5-cohort non-overlapping human bulk meta-analysis (N = 306)
│   │   ├── cross_cohort/         # Within-donor 10-decile trajectories
│   │   ├── final_audited/        # Locked 18-donor / 20,667-cell zymogen, hurdle, HC3 & pathway tables
│   │   ├── final_meta/           # Cubic UMI-residualized deciles & 3-cohort meta tables
│   │   ├── gse155698/            # Steele et al. tissue validation outputs
│   │   ├── gse229413/            # Carpenter et al. Gift-of-Life SoupX donor outputs
│   │   └── pdik1l_grade_pb/      # Within-donor TMM pseudobulk & TME compartment contrasts
│   └── figures/                  # 4 publication-grade 600-DPI figures (FigH1–FigH4, PNG + vector PDF)
└── README.md
```

## Publication Figures (`human_arm/figures/`)

1. **`FigH1_Zymogen_Audit_and_Hurdle_18Donors`** — Zymogen-compositional benchmark (`Raw UMI/cell`, `Non-Zymogen CPM`, `TMM`) vs. housekeeping controls (*PPIA*, *GAPDH*, *ACTB*, *RPL13A*) and 18-donor two-part hurdle recruitment (*ANO6*, *PRKCA*, *CAMK2D*, *EGR1*).
2. **`FigH2_TME_Contrasts_and_Bulk_Masking`** — Within-donor pancreatic TME compartment *ANO6* contrasts alongside the 5-cohort non-overlapping bulk pancreas forest plot (`N = 303`, `I² = 0.0%`).
3. **`FigH3_Circuit_Pathways_and_Structural_Rewiring`** — 3-cohort (`20,667` cells) zymogen+proliferation+UPR-adjusted HC3 circuit, `ANO6+` vs. `ANO6−` pathway module meta-analysis (`NF-κB Inflammation`, `q = 8.5 × 10⁻¹²`), and AlphaFold v6 dual-species loop geometry.
4. **`FigH4_WithinDonor_Decile_Trajectories_and_DualSpecies_Synthesis`** — Donor-weighted mean ± SEM 10-decile ADM trajectories (`D0 → D9`) and direct Mouse vs. Human TMM regulatory comparison.

## Three-Tier Archival Architecture

- **Tier 1 (This Repository):** All audited analysis scripts, locked CSV summary tables, and 600-DPI vector/raster figures.
- **Tier 2 (Google Drive Archive — `ANO6_Pancreatitis_Tier2_Archive`):** Full formatted Word reports (`Ano6_Acute_Pancreatitis_Final_Report_Corrected.docx` and `ANO6_Dual_Species_Human_Translation_Final_Report.docx`).
- **Tier 3 (Local / GEO Public Repositories):** Raw GEO archives (`GSE188819`, `GSE212966`, `GSE229413`, `GSE155698`, `GSE15471`, `GSE62452`, `GSE71989`, `GSE91035`, `GSE143754`) and AlphaFold v6 PDB structures (`AF-Q6P9J9-F1.pdb`, `AF-Q4KMQ2-F1.pdb`) are excluded from Git via `.gitignore` and fetched programmatically by the pipeline scripts.

## Environment & Reproduction

```bash
conda activate isoform_env
python3 human_arm/scripts/step11d_audit_gse155698_and_lock.py
python3 human_arm/scripts/step11e_pdik1l_gap_closure.py
python3 human_arm/scripts/step12_generate_pub_figures.py
python3 human_arm/scripts/step12b_generate_figH4.py
python3 human_arm/scripts/step13_build_dual_species_report.py
```
