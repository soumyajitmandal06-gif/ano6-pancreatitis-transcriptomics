import scanpy as sc
import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
import urllib.request
import gzip
import io
import os

print("=== 1. DIAGNOSING THE ACINAR TMM LIBRARY SIZE ARTIFACT ===")
adata = sc.read_h5ad("pancreas_grn_raw.h5ad")
acinar = adata[adata.obs["annotated_clusters"] == "Acinar"].copy()

for s in ["WT_36", "WT_88", "CER_89", "CER_90"]:
    sub = acinar[acinar.obs["Sample"] == s]
    total_umis = sub.X.sum()
    umis_per_cell = total_umis / sub.n_obs
    genes_per_cell = (sub.X > 0).sum(axis=1).mean()
    print(f"Sample {s:6s} | Cells: {sub.n_obs:4d} | Total UMIs: {int(total_umis):8d} | Mean UMIs/Cell: {umis_per_cell:7.1f} | Mean Genes/Cell: {genes_per_cell:6.1f}")

print("\n=== 2. REPLICATE-LEVEL BINOMIAL & QUASIPOISSON CELL-OFFSET MODELS (DECONTX CLEAN) ===")
# Using the exact DecontX clean counts & cell totals from Stage 1/2
df_rep = pd.DataFrame({
    "Sample": ["WT_36", "WT_88", "CER_89", "CER_90"],
    "Condition": pd.Categorical(["WT", "WT", "CER", "CER"], categories=["WT", "CER"]),
    "Cells": [853, 917, 1542, 1094],
    "Ano6_Counts": [7, 4, 94, 54],
    "Ano6_Pos_Cells": [int(round(853 * 0.0082)), int(round(917 * 0.0044)),
                       int(round(1542 * 0.0538)), int(round(1094 * 0.0466))]
})
df_rep["Ano6_Neg_Cells"] = df_rep["Cells"] - df_rep["Ano6_Pos_Cells"]
df_rep["Counts_Per_1k_Cells"] = (df_rep["Ano6_Counts"] / df_rep["Cells"]) * 1000

print(df_rep[["Sample", "Condition", "Cells", "Ano6_Counts", "Counts_Per_1k_Cells", "Ano6_Pos_Cells"]].to_string(index=False))

# Model A: Negative Binomial / Poisson GLM with log(Cells) offset (Per-Cell Rate Ratio)
glm_rate = smf.glm(
    formula="Ano6_Counts ~ Condition",
    data=df_rep,
    family=sm.families.Poisson(),
    offset=np.log(df_rep["Cells"])
).fit()
rate_log2fc = glm_rate.params["Condition[T.CER]"] / np.log(2)
rate_pval = glm_rate.pvalues["Condition[T.CER]"]

# Model B: Binomial Logistic GLM on Detection Frequency (% Ano6+ cells per replicate)
glm_det = sm.GLM(
    endog=df_rep[["Ano6_Pos_Cells", "Ano6_Neg_Cells"]].values,
    exog=sm.add_constant((df_rep["Condition"] == "CER").astype(int)),
    family=sm.families.Binomial()
).fit()
det_or = np.exp(glm_det.params[1])
det_pval = glm_det.pvalues[1]

# Model C: Replicate-level Welch's t-test on log2(Counts_Per_1k_Cells + 1) & Detection %
wt_det = [0.82, 0.44]
cer_det = [5.38, 4.66]
t_stat, t_pval = stats.ttest_ind(cer_det, wt_det, equal_var=False)

print(f"\n-> Per-Cell Transcript Rate Model: log2FC = +{rate_log2fc:.3f} ({2**rate_log2fc:.2f}x fold), P = {rate_pval:.3e}")
print(f"-> Replicate Detection Frequency GLM: Odds Ratio = {det_or:.2f}x, P = {det_pval:.3e}")
print(f"-> Sample-Level Welch t-test on % Ano6+ Detection (n=2 vs n=2): t = {t_stat:.2f}, P = {t_pval:.4f}")