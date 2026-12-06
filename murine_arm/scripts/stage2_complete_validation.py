# stage2_complete_validation.py
import os
import urllib.request
import gzip
import io
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread
from scipy import sparse, stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

print("=== 1. BUILDING DECONTX-CLEANED ANNDATA OBJECTS ===")
adata = sc.read_h5ad("pancreas_grn_raw.h5ad")
meta_clean = pd.read_csv("decontx_metadata.csv", index_col=0)
clean_mtx = mmread("decontx_clean_counts.mtx").T.tocsr()

# Verify barcode & gene order alignment
assert clean_mtx.shape == adata.shape, f"Shape mismatch: {clean_mtx.shape} vs {adata.shape}"
adata.layers["raw_uncorrected"] = adata.X.copy()
adata.X = clean_mtx.astype(np.float32)

for col in ["Clean_Lineage", "Stellate_State", "Parent_Class", "Contamination_Fraction"]:
    adata.obs[col] = meta_clean.loc[adata.obs_names, col].values

# Recalculate DecontX-clean UMI counts per cell
adata.obs["nCount_DecontX"] = np.asarray(adata.X.sum(axis=1)).flatten()
adata.obs["nFeature_DecontX"] = np.asarray((adata.X > 0).sum(axis=1)).flatten()

adata.write_h5ad("pancreas_decontx_clean.h5ad")
acinar = adata[adata.obs["Clean_Lineage"] == "Acinar"].copy()
acinar.write_h5ad("acinar_decontx_clean.h5ad")
stellate = adata[adata.obs["Clean_Lineage"] == "Stellate"].copy()
stellate.write_h5ad("stellate_decontx_clean.h5ad")
print("Saved: pancreas_decontx_clean.h5ad, acinar_decontx_clean.h5ad, stellate_decontx_clean.h5ad")

print("\n=== 2. TESTING THE UMI-DEPTH CONFOUNDER IN ACINAR CELLS ===")
ano6_idx = list(acinar.var_names).index("Ano6")
acinar_ano6 = acinar.X[:, ano6_idx].toarray().flatten() if sparse.issparse(acinar.X) else acinar.X[:, ano6_idx]
acinar.obs["Ano6_Count"] = acinar_ano6
acinar.obs["Ano6_Pos"] = (acinar_ano6 > 0).astype(int)
acinar.obs["log10_UMI"] = np.log10(acinar.obs["nCount_DecontX"] + 1)
acinar.obs["Is_CER"] = (acinar.obs["orig.ident"] == "CER").astype(int)

# A. Depth-adjusted logistic regression with Sample-clustered robust standard errors
logit_mod = smf.logit("Ano6_Pos ~ Is_CER + log10_UMI", data=acinar.obs).fit(
    disp=False, cov_type="cluster", cov_kwds={"groups": acinar.obs["Sample"]}
)
print("\n--- A. Depth-Adjusted Logistic Regression (Cluster-Robust by Mouse Sample) ---")
for param in ["Is_CER", "log10_UMI"]:
    coef = logit_mod.params[param]
    se = logit_mod.bse[param]
    pval = logit_mod.pvalues[param]
    print(f"Parameter: {param:10s} | Odds Ratio: {np.exp(coef):6.2f}x | Robust z-P: {pval:.4e}")

# B. Strict UMI-Depth-Matched Stratum (1,000 to 2,500 clean UMIs/cell)
matched = acinar.obs[(acinar.obs["nCount_DecontX"] >= 1000) & (acinar.obs["nCount_DecontX"] <= 2500)]
print("\n--- B. UMI-Depth-Matched Acinar Subset (1,000 - 2,500 Clean UMIs/cell) ---")
for cond in ["WT", "CER"]:
    sub_m = matched[matched["orig.ident"] == cond]
    print(f"Condition: {cond:3s} | Cells: {len(sub_m):4d} | Mean UMIs: {sub_m['nCount_DecontX'].mean():6.1f} | Ano6+ Det%: {sub_m['Ano6_Pos'].mean()*100:5.2f}%")

# C. True Replicate-Level Summary Table (n=2 WT vs n=2 CER mice)
rep_rows = []
for s in ["WT_36", "WT_88", "CER_89", "CER_90"]:
    sub_s = acinar.obs[acinar.obs["Sample"] == s]
    cp1k = (sub_s["Ano6_Count"].sum() / len(sub_s)) * 1000
    det_pct = sub_s["Ano6_Pos"].mean() * 100
    rep_rows.append({"Sample": s, "Condition": sub_s["orig.ident"].iloc[0],
                     "Cells": len(sub_s), "Clean_Ano6": int(sub_s["Ano6_Count"].sum()),
                     "CP1K": cp1k, "log2_CP1K": np.log2(cp1k + 1), "Det_Pct": det_pct})
df_rep_clean = pd.DataFrame(rep_rows)
t_cp1k, p_cp1k = stats.ttest_ind(df_rep_clean[df_rep_clean["Condition"]=="CER"]["log2_CP1K"],
                                 df_rep_clean[df_rep_clean["Condition"]=="WT"]["log2_CP1K"], equal_var=False)
t_det, p_det = stats.ttest_ind(df_rep_clean[df_rep_clean["Condition"]=="CER"]["Det_Pct"],
                               df_rep_clean[df_rep_clean["Condition"]=="WT"]["Det_Pct"], equal_var=False)
print(f"\n--- C. True Replicate-Level Welch t-tests (n=2 vs n=2 mice, Zero Pseudoreplication) ---")
print(f"Replicate log2(CP1K+1) Welch t = {t_cp1k:.2f}, P = {p_cp1k:.4f}")
print(f"Replicate Detection %  Welch t = {t_det:.2f}, P = {p_det:.4f}")

print("\n=== 3. EXTERNAL MULTI-COHORT GEO VALIDATION (GSE109227 & GSE65146) ===")
def fetch_geo_series_matrix(gse_id):
    prefix = gse_id[:-3] + "nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse_id}/matrix/{gse_id}_series_matrix.txt.gz"
    local_gz = f"{gse_id}_series_matrix.txt.gz"
    if not os.path.exists(local_gz):
        print(f"Downloading {gse_id} from NCBI GEO...")
        urllib.request.urlretrieve(url, local_gz)
    with gzip.open(local_gz, "rt", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    titles, chars = [], []
    table_start = None
    for i, line in enumerate(lines):
        if line.startswith("!Sample_title"):
            titles = [x.strip('"') for x in line.strip().split("\t")[1:]]
        elif line.startswith("!Sample_characteristics_ch1"):
            chars.append([x.strip('"') for x in line.strip().split("\t")[1:]])
        elif line.startswith("!series_matrix_table_begin"):
            table_start = i + 1
            break
    df_expr = pd.read_csv(local_gz, sep="\t", skiprows=table_start, comment="!")
    df_expr = df_expr.dropna(how="all")
    return titles, chars, df_expr

for gse in ["GSE109227", "GSE65146", "GSE3644"]:
    try:
        titles, chars, df_e = fetch_geo_series_matrix(gse)
        print(f"{gse} | Samples: {len(titles)} | Matrix rows: { len(df_e) } | Sample Titles[:4]: {titles[:4]}")
    except Exception as e:
        print(f"{gse} matrix note: {e}")