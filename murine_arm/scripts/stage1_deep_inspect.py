import scanpy as sc
import pandas as pd
import numpy as np
from scipy.io import mmread
import os

print("=== 1. INSPECTING FULL PANCREAS ANNDATA (32,830 CELLS) ===")
adata = sc.read_h5ad("pancreas_grn_raw.h5ad")

print("\n--- A. Cross-Tabulation of orig.ident vs Sample ---")
print(pd.crosstab(adata.obs["orig.ident"], adata.obs["Sample"]))

print("\n--- B. Annotated Clusters Breakdown by Condition ---")
ct_table = pd.crosstab(adata.obs["annotated_clusters"], adata.obs["orig.ident"])
ct_table["WT_%"] = (ct_table.get("WT", 0) / ct_table.get("WT", 1).sum()) * 100
ct_table["CER_%"] = (ct_table.get("CER", 0) / ct_table.get("CER", 1).sum()) * 100
print(ct_table)

print("\n--- C. Auditing Count Matrix Integrity (Raw Integers vs Normalized) ---")
sample_vals = adata.X[:100, :100].toarray() if hasattr(adata.X, "toarray") else adata.X[:100, :100]
is_integer = np.all(np.equal(np.mod(sample_vals, 1), 0))
print(f"Is adata.X storing raw integer counts? {is_integer}")
print(f"Max value in adata.X slice: {sample_vals.max():.2f}")
if adata.raw is not None:
    raw_slice = adata.raw.X[:100, :100].toarray() if hasattr(adata.raw.X, "toarray") else adata.raw.X[:100, :100]
    print(f"Is adata.raw.X storing raw integers? {np.all(np.equal(np.mod(raw_slice, 1), 0))}")

print("\n--- D. Auditing Target & Ambient Soup Genes Across Lineages ---")
genes_to_check = ["Ano6", "Lyz2", "Cd68", "C1qa", "Krt8", "Krt18", "Krt19", "Reg3g", "Col1a1", "Spp1", "Lgals1"]
use_raw = adata.raw is not None

records = []
for clust in adata.obs["annotated_clusters"].unique():
    for cond in adata.obs["orig.ident"].unique():
        mask = (adata.obs["annotated_clusters"] == clust) & (adata.obs["orig.ident"] == cond)
        n_cells = mask.sum()
        if n_cells == 0:
            continue
        sub = adata.raw[mask, genes_to_check].X if use_raw else adata[mask, genes_to_check].X
        if hasattr(sub, "toarray"):
            sub = sub.toarray()
        
        ano6_idx = genes_to_check.index("Ano6")
        lyz2_idx = genes_to_check.index("Lyz2")
        cd68_idx = genes_to_check.index("Cd68")
        
        ano6_sum = sub[:, ano6_idx].sum()
        ano6_det = (sub[:, ano6_idx] > 0).mean() * 100
        lyz2_det = (sub[:, lyz2_idx] > 0).mean() * 100
        cd68_det = (sub[:, cd68_idx] > 0).mean() * 100
        
        records.append({
            "Cluster": clust,
            "Condition": cond,
            "Cells": n_cells,
            "Ano6_Sum": ano6_sum,
            "Ano6_Det%": round(ano6_det, 2),
            "Lyz2_Det%": round(lyz2_det, 2),
            "Cd68_Det%": round(cd68_det, 2)
        })

df_audit = pd.DataFrame(records).sort_values(by=["Cluster", "Condition"])
print(df_audit.to_string(index=False))

print("\n=== 2. CHECKING IF final_qc_data HAS >5% MITO CELLS ===")
if os.path.exists("./final_qc_data/genes.tsv"):
    genes_qc = pd.read_csv("./final_qc_data/genes.tsv", sep="\t", header=None)
    print(f"final_qc_data gene count: {len(genes_qc)}")