import os
import warnings
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse, stats

warnings.filterwarnings("ignore")

os.makedirs("human_arm/results", exist_ok=True)
ad = sc.read_h5ad("data_raw/human/gse212966_annotated_raw.h5ad")
X = ad.X.tocsc() if sparse.issparse(ad.X) else sparse.csc_matrix(ad.X)
var_idx = {g: i for i, g in enumerate(ad.var_names)}

def get_gene(gene, mask=None):
    if gene not in var_idx:
        return np.zeros(ad.n_obs if mask is None else mask.sum(), dtype=np.float64)
    col = X[:, var_idx[gene]].toarray().ravel().astype(np.float64)
    return col if mask is None else col[mask]

print("=================================================================")
print("1. HUMAN MYELOID SOUP AUDIT (STRICT MYELOID vs. ENDOGENOUS LYZ)")
print("=================================================================")
soup_genes = ["C1QA", "C1QB", "TYROBP", "CD68", "LYZ"]
rows = []
for lin in ["Acinar", "Ductal_Epi", "Macrophage", "Stellate_CAF", "Endothelial", "Lymphoid"]:
    for cond in ["ADJ", "PDAC"]:
        m = ((ad.obs["Clean_Lineage"] == lin) & (ad.obs["Condition"] == cond)).values
        row = {"Lineage": lin, "Cond": cond, "Cells": int(m.sum())}
        for g in soup_genes:
            row[f"{g}_Det%"] = round(float((get_gene(g, m) > 0).mean() * 100), 2)
        rows.append(row)
df_soup = pd.DataFrame(rows)
print(df_soup.to_string(index=False))
df_soup.to_csv("human_arm/results/gse212966_myeloid_soup_audit.csv", index=False)

print("\n=================================================================")
print("2. ACINAR QC & DONOR-LEVEL UMI-NORMALIZED ANO6 CPM (ADJ vs PDAC)")
print("=================================================================")
ac_mask = (ad.obs["Clean_Lineage"] == "Acinar").values
ac_obs = ad.obs.loc[ac_mask].copy()
for g in ["ANO6", "KLF6", "EGR1", "RELA", "KRT8", "KRT19", "SOX9", "PRSS1", "CPA1", "C1QA"]:
    ac_obs[g] = get_gene(g, ac_mask)

donor_rows = []
for donor in sorted(ac_obs["Donor"].unique()):
    for cond in ["ADJ", "PDAC"]:
        sub = ac_obs[(ac_obs["Donor"] == donor) & (ac_obs["Condition"] == cond)]
        tot_umi = sub["total_counts"].sum()
        donor_rows.append({
            "Donor": donor, "Cond": cond, "Cells": len(sub),
            "Med_UMI": round(float(sub["total_counts"].median()), 0),
            "Med_MT%": round(float(sub["pct_counts_mt"].median()), 2),
            "ANO6_Det%": round(float((sub["ANO6"] > 0).mean() * 100), 2),
            "ANO6_CPM": round(float(sub["ANO6"].sum() / tot_umi * 1e6) if tot_umi > 0 else 0, 2),
            "KLF6_CPM": round(float(sub["KLF6"].sum() / tot_umi * 1e6) if tot_umi > 0 else 0, 2),
            "KRT19_CPM": round(float(sub["KRT19"].sum() / tot_umi * 1e6) if tot_umi > 0 else 0, 2),
            "C1QA_Det%": round(float((sub["C1QA"] > 0).mean() * 100), 2),
        })
df_donor = pd.DataFrame(donor_rows)
print(df_donor.to_string(index=False))
df_donor.to_csv("human_arm/results/gse212966_acinar_donor_cpm.csv", index=False)

piv = df_donor.pivot(index="Donor", columns="Cond", values=["Cells", "ANO6_CPM", "KLF6_CPM", "KRT19_CPM"])
valid_d = piv[(piv["Cells"]["ADJ"] >= 50) & (piv["Cells"]["PDAC"] >= 50)].index.tolist()
print(f"\nPaired donors (>=50 acinar cells in both ADJ & PDAC): {valid_d} (n={len(valid_d)})")
for feat in ["ANO6_CPM", "KLF6_CPM", "KRT19_CPM"]:
    a = piv.loc[valid_d, (feat, "ADJ")].values
    p = piv.loc[valid_d, (feat, "PDAC")].values
    t_stat, p_val = stats.ttest_rel(p, a)
    print(f"  Paired {feat:10s}: ADJ mean={a.mean():.2f}, PDAC mean={p.mean():.2f}, paired t={t_stat:+.3f}, P={p_val:.4f}")

print("\n=================================================================")
print("3. NON-CIRCULAR HUMAN ADM MODULE SCORE: 10-DECILE WAVE IN ACINAR")
print("=================================================================")
duct_markers = [g for g in ["KRT8", "KRT19", "SOX9", "EPCAM", "SPP1", "MMP7", "CLU", "TFF1"] if g in var_idx]
acin_markers = [g for g in ["PRSS1", "PRSS2", "CPA1", "CPB1", "CTRB1", "CTRB2", "PNLIP", "CELA3A"] if g in var_idx]
print(f"Ductal/ADM markers ({len(duct_markers)}): {duct_markers}")
print(f"Mature Acinar markers ({len(acin_markers)}): {acin_markers}")

umi = ac_obs["total_counts"].values
def log_cp10k(g):
    return np.log1p(get_gene(g, ac_mask) / umi * 1e4)

duct_score = np.mean([log_cp10k(g) for g in duct_markers], axis=0)
acin_score = np.mean([log_cp10k(g) for g in acin_markers], axis=0)
ac_obs["ADM_Score"] = duct_score - acin_score

for label, sub_df in [("ALL Acinar (n=10,005)", ac_obs.copy()), ("ADJ Acinar only (n=8,577)", ac_obs[ac_obs["Condition"] == "ADJ"].copy())]:
    sub_df["Decile"] = pd.qcut(sub_df["ADM_Score"], 10, labels=False)
    dec_rows = []
    for d in range(10):
        g = sub_df[sub_df["Decile"] == d]
        tot = g["total_counts"].sum()
        dec_rows.append({
            "Decile": d,
            "Cells": len(g),
            "Med_UMI": round(float(g["total_counts"].median()), 0),
            "ADM_Mean": round(float(g["ADM_Score"].mean()), 3),
            "ANO6_Det%": round(float((g["ANO6"] > 0).mean() * 100), 2),
            "ANO6_CPM": round(float(g["ANO6"].sum() / tot * 1e6), 2),
            "KLF6_CPM": round(float(g["KLF6"].sum() / tot * 1e6), 2),
            "EGR1_CPM": round(float(g["EGR1"].sum() / tot * 1e6), 2),
            "RELA_CPM": round(float(g["RELA"].sum() / tot * 1e6), 2),
            "KRT19_CPM": round(float(g["KRT19"].sum() / tot * 1e6), 2),
            "C1QA_Det%": round(float((g["C1QA"] > 0).mean() * 100), 2),
        })
    df_dec = pd.DataFrame(dec_rows)
    print(f"\n--- {label} ---")
    print(df_dec.to_string(index=False))
    r_val, p_r = stats.pearsonr(df_dec["ANO6_CPM"], df_dec["KLF6_CPM"])
    rho, p_rho = stats.spearmanr(df_dec["Decile"], df_dec["ANO6_CPM"])
    fold_cpm = df_dec["ANO6_CPM"].max() / max(df_dec["ANO6_CPM"].iloc[0], 1e-6)
    print(f"  Peak/D0 ANO6 CPM ratio: {fold_cpm:.2f}x | Decile-vs-ANO6_CPM Spearman rho={rho:+.3f} (P={p_rho:.4e})")
    print(f"  ANO6_CPM vs KLF6_CPM across 10 deciles: R^2={r_val**2:.4f} (r={r_val:+.3f}, P={p_r:.4e})")
    if "ADJ" in label:
        df_dec.to_csv("human_arm/results/gse212966_adj_acinar_10deciles.csv", index=False)
    else:
        df_dec.to_csv("human_arm/results/gse212966_all_acinar_10deciles.csv", index=False)

print("\n=================================================================")
print("4. ANALYTICAL HC3 PARTIAL REGRESSION CIRCUIT IN HUMAN ACINAR CELLS")
print("=================================================================")
def hc3_ols(y, X_mat):
    XtX_inv = np.linalg.pinv(X_mat.T @ X_mat)
    beta = XtX_inv @ (X_mat.T @ y)
    resid = y - X_mat @ beta
    h = np.sum((X_mat @ XtX_inv) * X_mat, axis=1)
    h = np.clip(h, 0, 0.9999)
    scale = (resid / (1.0 - h)) ** 2
    meat = (X_mat.T * scale) @ X_mat
    cov_hc3 = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov_hc3), 1e-18))
    t_vals = beta / se
    df_res = len(y) - X_mat.shape[1]
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df_res)
    return beta, se, t_vals, p_vals

cov_df = pd.DataFrame({
    "intercept": 1.0,
    "log_umi": np.log1p(ac_obs["total_counts"].values),
    "pct_mt": ac_obs["pct_counts_mt"].values,
    "is_pdac": (ac_obs["Condition"] == "PDAC").astype(float).values,
})
for d in sorted(ac_obs["Donor"].unique())[1:]:
    cov_df[f"d_{d}"] = (ac_obs["Donor"] == d).astype(float).values
C_base = cov_df.values

log_genes = {g: np.log1p(ac_obs[g].values / ac_obs["total_counts"].values * 1e4)
             for g in ["RELA", "ANO6", "KLF6", "EGR1", "KRT8", "KRT19"]}

edges = [
    ("RELA", "ANO6"),
    ("ANO6", "KLF6"),
    ("ANO6", "EGR1"),
    ("KLF6", "KRT8"),
    ("KLF6", "KRT19"),
    ("ANO6", "KRT8"),
    ("ANO6", "KRT19"),
]
edge_rows = []
for src, dst in edges:
    X_mat = np.column_stack([log_genes[src], C_base])
    beta, se, t_v, p_v = hc3_ols(log_genes[dst], X_mat)
    edge_rows.append({
        "Edge": f"{src} -> {dst}",
        "Beta_HC3": round(float(beta[0]), 5),
        "SE_HC3": round(float(se[0]), 5),
        "t_stat": round(float(t_v[0]), 3),
        "P_value": f"{p_v[0]:.3e}",
    })
df_edges = pd.DataFrame(edge_rows)
print(df_edges.to_string(index=False))
df_edges.to_csv("human_arm/results/gse212966_hc3_circuit.csv", index=False)
