import glob, os, re
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.io import mmread

print("=================================================================")
print("1. LOADING ALL 12 PAIRED HUMAN SAMPLES FROM GSE212966")
print("=================================================================")
raw_dir = "data_raw/human/GSE212966"
mtx_files = sorted(glob.glob(os.path.join(raw_dir, "*_matrix.mtx.gz")))
print(f"Found {len(mtx_files)} sample matrices.")

adatas = []
for mf in mtx_files:
    prefix = mf.replace("_matrix.mtx.gz", "")
    base = os.path.basename(prefix)
    # e.g., GSM6567157_PDAC1 or GSM6567165_ADJ1
    parts = base.split("_")
    gsm, sample_id = parts[0], parts[1]
    cond = "PDAC" if sample_id.startswith("PDAC") else "ADJ"
    donor_num = re.findall(r"\d+", sample_id)[0]
    donor_id = f"Donor_{donor_num}"

    bc_f = prefix + "_barcodes.tsv.gz"
    gn_f = prefix + "_genes.tsv.gz"
    if not os.path.exists(gn_f):
        gn_f = prefix + "_features.tsv.gz"

    X = mmread(mf).T.tocsr().astype(np.float32)
    bcs = pd.read_csv(bc_f, header=None, sep="\t")[0].astype(str).values
    gns_df = pd.read_csv(gn_f, header=None, sep="\t")
    gene_syms = gns_df[1].astype(str).values if gns_df.shape[1] >= 2 else gns_df[0].astype(str).values

    ad = sc.AnnData(X=X)
    ad.obs_names = [f"{sample_id}_{b}" for b in bcs]
    ad.var_names = gene_syms
    ad.var_names_make_unique()
    ad.obs["GSM"] = gsm
    ad.obs["Sample"] = sample_id
    ad.obs["Donor"] = donor_id
    ad.obs["Condition"] = cond
    adatas.append(ad)
    print(f"  Loaded {sample_id:6s} ({donor_id}, {cond:4s}): {ad.n_obs:6d} cells x {ad.n_vars:5d} genes")

adata = sc.concat(adatas, join="inner", merge="same")
adata.layers["counts"] = adata.X.copy()
print(f"\nCombined Raw GSE212966: {adata.n_obs:,} cells x {adata.n_vars:,} genes")

print("\n=================================================================")
print("2. QUALITY CONTROL & MITOCHONDRIAL AUDIT")
print("=================================================================")
adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True)

# Standard human surgical pancreas QC: >=500 UMIs, >=300 genes, <20% MT
qc_mask = (
    (adata.obs["total_counts"] >= 500) &
    (adata.obs["n_genes_by_counts"] >= 300) &
    (adata.obs["pct_counts_mt"] < 20.0)
)
print(f"Retained after QC (>=500 UMI, >=300 genes, <20% MT): {qc_mask.sum():,} / {adata.n_obs:,} cells ({qc_mask.mean()*100:.1f}%)")
adata = adata[qc_mask].copy()

print("\n=================================================================")
print("3. CLUSTERING & CANONICAL HUMAN LINEAGE ANNOTATION")
print("=================================================================")
ad_norm = adata.copy()
sc.pp.normalize_total(ad_norm, target_sum=1e4)
sc.pp.log1p(ad_norm)
sc.pp.highly_variable_genes(ad_norm, n_top_genes=2500, flavor="seurat", batch_key="Sample")
ad_hvg = ad_norm[:, ad_norm.var["highly_variable"]].copy()
sc.pp.scale(ad_hvg, max_value=10)
sc.tl.pca(ad_hvg, n_comps=30)
sc.pp.neighbors(ad_hvg, n_neighbors=20, n_pcs=25)
sc.tl.leiden(ad_hvg, resolution=0.6, random_state=42)
adata.obs["leiden"] = ad_hvg.obs["leiden"].values
adata.obsm["X_pca"] = ad_hvg.obsm["X_pca"]

markers = {
    "Acinar":      ["PRSS1", "CPA1", "CELA3A", "CTRB1", "PNLIP"],
    "Ductal_Epi":  ["KRT19", "SOX9", "MMP7", "CFTR", "EPCAM"],
    "Macrophage":  ["LYZ", "CD68", "C1QA", "C1QB", "APOE"],
    "Stellate_CAF":["COL1A1", "COL1A2", "DCN", "LUM", "ACTA2"],
    "Endothelial": ["PECAM1", "VWF", "PLVAP", "CLDN5"],
    "Lymphoid":    ["CD3D", "CD3E", "NKG7", "MS4A1", "CD79A"],
    "Endocrine":   ["INS", "GCG", "SST", "CHGA"]
}

# Score each Leiden cluster by mean log-normalized marker expression
clust_labels = {}
for cl in sorted(adata.obs["leiden"].unique(), key=lambda x: int(x)):
    idx = np.where(adata.obs["leiden"] == cl)[0]
    scores = {}
    for lin, glist in markers.items():
        present = [g for g in glist if g in ad_norm.var_names]
        if present:
            sub_x = ad_norm.X[idx][:, [ad_norm.var_names.get_loc(g) for g in present]]
            scores[lin] = float(sub_x.mean())
    best_lin = max(scores, key=scores.get)
    clust_labels[cl] = best_lin

adata.obs["Clean_Lineage"] = adata.obs["leiden"].map(clust_labels)
parent_map = {
    "Acinar": "Epithelial", "Ductal_Epi": "Epithelial", "Endocrine": "Epithelial",
    "Macrophage": "Myeloid", "Stellate_CAF": "Stromal",
    "Endothelial": "Endothelial", "Lymphoid": "Lymphoid"
}
adata.obs["Parent_Class"] = adata.obs["Clean_Lineage"].map(parent_map)

print("\n--- Lineage Composition (ADJ vs. PDAC) ---")
comp = pd.crosstab(adata.obs["Clean_Lineage"], adata.obs["Condition"])
comp["ADJ_%"] = (comp["ADJ"] / comp["ADJ"].sum() * 100).round(2)
comp["PDAC_%"] = (comp["PDAC"] / comp["PDAC"].sum() * 100).round(2)
print(comp.to_string())

print("\n--- Per-Donor Acinar Cell Yield (>=50 cells/donor gate) ---")
ac_tab = pd.crosstab(adata.obs[adata.obs["Clean_Lineage"] == "Acinar"]["Donor"],
                     adata.obs[adata.obs["Clean_Lineage"] == "Acinar"]["Condition"])
print(ac_tab.to_string())

print("\n--- Pre-DecontX ANO6 & Macrophage Soup (LYZ) Audit ---")
raw_X = adata.layers["counts"]
ano6_i = adata.var_names.get_loc("ANO6")
lyz_i = adata.var_names.get_loc("LYZ")
ano6_v = raw_X[:, ano6_i].toarray().flatten()
lyz_v = raw_X[:, lyz_i].toarray().flatten()
adata.obs["ANO6_raw"] = ano6_v
adata.obs["LYZ_raw"] = lyz_v

audit_rows = []
for lin in ["Acinar", "Ductal_Epi", "Macrophage", "Stellate_CAF", "Endothelial", "Lymphoid", "Endocrine"]:
    for cond in ["ADJ", "PDAC"]:
        sub = adata.obs[(adata.obs["Clean_Lineage"] == lin) & (adata.obs["Condition"] == cond)]
        if len(sub) == 0:
            continue
        audit_rows.append({
            "Lineage": lin, "Cond": cond, "Cells": len(sub),
            "Mean_UMI": round(sub["total_counts"].mean(), 1),
            "Raw_ANO6_Sum": int(sub["ANO6_raw"].sum()),
            "Raw_ANO6_CP1K": round(sub["ANO6_raw"].sum() / len(sub) * 1000, 2),
            "Raw_ANO6_Det%": round((sub["ANO6_raw"] > 0).mean() * 100, 2),
            "Raw_LYZ_Det%": round((sub["LYZ_raw"] > 0).mean() * 100, 2)
        })
df_aud = pd.DataFrame(audit_rows)
print(df_aud.to_string(index=False))
df_aud.to_csv("human_arm/results/gse212966_pre_decontx_audit.csv", index=False)

adata.write_h5ad("data_raw/human/gse212966_annotated_raw.h5ad")
print("\nSaved: data_raw/human/gse212966_annotated_raw.h5ad")
