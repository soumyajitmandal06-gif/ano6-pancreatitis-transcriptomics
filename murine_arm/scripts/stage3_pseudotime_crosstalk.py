import scanpy as sc
import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt

print("=== 1. PREPARING ACINAR METAPLASTIC TRAJECTORY (PSEUDOTIME) ===")
acinar = sc.read_h5ad("acinar_decontx_clean.h5ad")

# Isolate the core ADM structural markers and Ano6
adm_genes = ["Ano6", "Krt8", "Krt18", "Krt19", "Reg3g", "Prss1"]
acinar = acinar[:, adm_genes].copy()

# Compute highly variable neighbors and Diffusion Maps
sc.pp.neighbors(acinar, n_neighbors=15, use_rep="X")
sc.tl.diffmap(acinar)

# Set the 'root' cell as a healthy WT acinar cell (high Prss1, low Krt19)
prss1_idx = list(acinar.var_names).index("Prss1")
wt_mask = acinar.obs["orig.ident"] == "WT"
root_id = acinar[wt_mask].X[:, prss1_idx].argmax()
acinar.uns["iroot"] = np.flatnonzero(wt_mask)[root_id]

# Compute Diffusion Pseudotime (DPT)
sc.tl.dpt(acinar)
print("-> Diffusion Pseudotime (DPT) computed across Acinar ADM trajectory.")

# Correlate Ano6 expression with the Pseudotime gradient
ano6_idx = list(acinar.var_names).index("Ano6")
ano6_expr = acinar.X[:, ano6_idx].toarray().flatten() if sp.issparse(acinar.X) else acinar.X[:, ano6_idx]
dpt = acinar.obs["dpt_pseudotime"].values
corr = np.corrcoef(dpt, ano6_expr)[0, 1]
print(f"-> Pearson Correlation (Ano6 vs ADM Pseudotime): r = {corr:.3f}")

print("\n=== 2. PARACRINE CROSSTALK: MACROPHAGE & STELLATE AXIS ===")
# Load the full decontaminated dataset to assess cross-lineage receptor-ligand pairs
adata = sc.read_h5ad("pancreas_decontx_clean.h5ad")

# Define the Ano6 Scramblase -> Efferocytosis / TAM Receptor Axis
lr_genes = ["Gas6", "Pros1", "Axl", "Mertk", "Tyro3", "Spp1", "Cd44"]
present_lr = [g for g in lr_genes if g in adata.var_names]

records = []
for lin in ["Acinar", "Macrophage", "Stellate"]:
    for cond in ["WT", "CER"]:
        mask = (adata.obs["Clean_Lineage"] == lin) & (adata.obs["orig.ident"] == cond)
        sub_x = adata[mask, present_lr].X
        if sp.issparse(sub_x):
            sub_x = sub_x.toarray()
        
        det_rates = (sub_x > 0).mean(axis=0) * 100
        row = {"Lineage": lin, "Condition": cond}
        row.update({g: f"{d:.1f}%" for g, d in zip(present_lr, det_rates)})
        records.append(row)

df_lr = pd.DataFrame(records).sort_values(by=["Lineage", "Condition"])
print("\nDetection % of Key TAM/Efferocytosis & Fibrotic Receptors/Ligands:")
print(df_lr.to_string(index=False))