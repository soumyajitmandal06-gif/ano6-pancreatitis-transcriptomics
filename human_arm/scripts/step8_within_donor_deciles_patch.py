import os, glob, warnings
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io as sp_io, sparse, stats

warnings.filterwarnings("ignore")
os.makedirs("human_arm/results/cross_cohort", exist_ok=True)

duct_m = ["KRT8", "KRT19", "SOX9", "EPCAM", "SPP1", "MMP7", "CLU", "TFF1"]
acin_m = ["PRSS1", "PRSS2", "CPA1", "CPB1", "CTRB1", "CTRB2", "PNLIP", "CELA3A"]

def within_donor_deciles(df, donor_col, label):
    """Bin each donor's verified acinar cells into 10 deciles independently, then average across donors."""
    per_d = []
    valid_donors = []
    for dn, sub in df.groupby(donor_col):
        if len(sub) < 200:
            continue
        valid_donors.append(dn)
        sub = sub.copy()
        # Residualize ADM score on log_umi WITHIN THIS DONOR ONLY
        lu = np.log1p(sub["UMI"].values)
        sl, ic = np.polyfit(lu, sub["ADM_Raw"].values, 1)
        sub["ADM_Resid"] = sub["ADM_Raw"].values - (sl * lu + ic)
        sub["Dec"] = pd.qcut(sub["ADM_Resid"], 10, labels=False)
        for d in range(10):
            g = sub[sub["Dec"] == d]
            tot = g["UMI"].sum()
            per_d.append({
                "Donor": dn, "Dec": d, "Cells": len(g),
                "Med_UMI": float(g["UMI"].median()),
                "ANO6_CPM": float(g["ANO6"].sum() / tot * 1e6),
                "ANO6_Det%": float((g["ANO6"] > 0).mean() * 100),
                "EGR1_CPM": float(g["EGR1"].sum() / tot * 1e6),
                "CAMK2D_CPM": float(g["CAMK2D"].sum() / tot * 1e6),
                "PRKCA_CPM": float(g["PRKCA"].sum() / tot * 1e6),
                "KRT19_CPM": float(g["KRT19"].sum() / tot * 1e6),
            })
    df_all = pd.DataFrame(per_d)
    agg = df_all.groupby("Dec").agg(
        Donors=("Donor", "nunique"),
        Med_UMI=("Med_UMI", "mean"),
        ANO6_CPM_Mean=("ANO6_CPM", "mean"),
        ANO6_CPM_SEM=("ANO6_CPM", lambda x: x.std(ddof=1)/np.sqrt(len(x))),
        ANO6_Det=("ANO6_Det%", "mean"),
        EGR1_CPM=("EGR1_CPM", "mean"),
        CAMK2D_CPM=("CAMK2D_CPM", "mean"),
        PRKCA_CPM=("PRKCA_CPM", "mean"),
        KRT19_CPM=("KRT19_CPM", "mean"),
    ).reset_index()
    print(f"\n=== {label} (Within-Donor 10-Decile Donor-Weighted Mean, n={len(valid_donors)} donors) ===")
    print(agg.round(2).to_string(index=False))
    rho, p_rho = stats.spearmanr(agg["Dec"], agg["ANO6_CPM_Mean"])
    fold = agg["ANO6_CPM_Mean"].max() / max(agg["ANO6_CPM_Mean"].iloc[0], 0.1)
    # Paired t-test across donors: D9 vs D0
    d0 = df_all[df_all["Dec"] == 0].set_index("Donor")["ANO6_CPM"]
    d9 = df_all[df_all["Dec"] == 9].set_index("Donor")["ANO6_CPM"]
    t_p, p_p = stats.ttest_rel(d9, d0)
    print(f"  Peak/D0 ANO6 CPM: {fold:.2f}x | Spearman rho={rho:+.3f} (P={p_rho:.3e}) | Paired D9 vs D0 across donors: t={t_p:+.2f}, P={p_p:.4f}")
    return agg, df_all

# 1. GSE212966 (Patched Verified Acinar)
ad = sc.read_h5ad("data_raw/human/gse212966_verified_clean.h5ad")
X = ad.X.tocsc() if sparse.issparse(ad.X) else sparse.csc_matrix(ad.X)
vi = {g: i for i, g in enumerate(ad.var_names)}
def gg(g, m): return X[:, vi[g]].toarray().ravel()[m].astype(np.float64) if g in vi else np.zeros(m.sum())
ac_m = (ad.obs["Clean_Lineage"] == "Acinar").values
keep = (sum(gg(g, ac_m) for g in ["PRSS1","CPA1","CTRB1","CELA3A"]) > 0) & (sum(gg(g, ac_m) for g in ["PTPRC","C1QA","C1QB","CD68"]) == 0)
m1 = np.zeros(ad.n_obs, dtype=bool); m1[np.where(ac_m)[0][keep]] = True
df1 = pd.DataFrame({"Donor": ad.obs.loc[m1, "Donor"].values, "UMI": ad.obs.loc[m1, "total_counts"].values})
df1["ADM_Raw"] = np.mean([np.log1p(gg(g, m1)/df1["UMI"].values*1e4) for g in duct_m if g in vi], axis=0) - \
                 np.mean([np.log1p(gg(g, m1)/df1["UMI"].values*1e4) for g in acin_m if g in vi], axis=0)
for g in ["ANO6","EGR1","CAMK2D","PRKCA","KRT19"]: df1[g] = gg(g, m1)
agg1, _ = within_donor_deciles(df1, "Donor", "GSE212966 Tumor-Adjacent Acinar")
agg1.to_csv("human_arm/results/cross_cohort/gse212966_within_donor_10deciles.csv", index=False)

# 2. GSE229413 (SoupX Healthy Organ Donors)
base = "data_raw/human/GSE229413_donors"
meta = pd.read_csv(os.path.join(base, "metadata.txt"), sep=r"\s+", quotechar='"')
bcs = pd.read_csv(os.path.join(base, "barcodes.tsv.gz"), header=None, sep="\t")[0].astype(str).values
fdf = pd.read_csv(os.path.join(base, "features.tsv.gz"), header=None, sep="\t")
genes = fdf[1].astype(str).values if fdf.shape[1] >= 2 else fdf[0].astype(str).values
meta = meta.reindex(bcs)
X2 = sp_io.mmread(glob.glob(os.path.join(base, "*soupX*mtx.gz"))[0]).T.tocsc()
vi2 = {}
for i, g in enumerate(genes):
    if g not in vi2: vi2[g] = i
def gg2(g, m): return X2[:, vi2[g]].toarray().ravel()[m].astype(np.float64) if g in vi2 else np.zeros(m.sum())
u2 = np.asarray(X2.sum(axis=1)).ravel().astype(np.float64)
mt2 = np.asarray(X2[:, [i for i, g in enumerate(genes) if g.startswith("MT-")]].sum(axis=1)).ravel() / np.maximum(u2, 1.0) * 100.0
ac2 = meta["cell_types"].astype(str).str.contains("acinar", case=False, na=False).values
k2 = (u2[ac2] >= 500) & (mt2[ac2] < 20.0) & (sum(gg2(g, ac2) for g in ["PRSS1","CPA1","CTRB1","CELA3A"]) > 0) & (sum(gg2(g, ac2) for g in ["PTPRC","C1QA","C1QB","CD68"]) == 0)
m2 = np.zeros(len(meta), dtype=bool); m2[np.where(ac2)[0][k2]] = True
df2 = pd.DataFrame({"Donor": meta["patient_id"].values[m2], "UMI": u2[m2]})
df2["ADM_Raw"] = np.mean([np.log1p(gg2(g, m2)/df2["UMI"].values*1e4) for g in duct_m if g in vi2], axis=0) - \
                 np.mean([np.log1p(gg2(g, m2)/df2["UMI"].values*1e4) for g in acin_m if g in vi2], axis=0)
for g in ["ANO6","EGR1","CAMK2D","PRKCA","KRT19"]: df2[g] = gg2(g, m2)
agg2, _ = within_donor_deciles(df2, "Donor", "GSE229413 Healthy Organ-Donor Acinar (SoupX)")
agg2.to_csv("human_arm/results/cross_cohort/gse229413_within_donor_10deciles.csv", index=False)
