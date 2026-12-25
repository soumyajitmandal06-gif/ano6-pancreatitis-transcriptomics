import os, glob, tarfile, tempfile, shutil, warnings
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse, stats

warnings.filterwarnings("ignore")
src_dir = "data_raw/human/GSE155698"
out_dir = "human_arm/results/gse155698"
os.makedirs(out_dir, exist_ok=True)

tarballs = sorted([f for f in glob.glob(os.path.join(src_dir, "*_TISSUE_*.tar.gz")) if "PBMC" not in f])
print(f"Found {len(tarballs)} whole-pancreas tissue tarballs in GSE155698 (PBMC excluded).", flush=True)

keep_genes = [
    "ANO6", "EGR1", "KLF6", "RELA", "KRT8", "KRT19", "SOX9", "EPCAM", "SPP1", "MMP7", "CLU", "TFF1",
    "PRSS1", "PRSS2", "CPA1", "CPB1", "CTRB1", "CTRB2", "PNLIP", "CELA3A",
    "PTPRC", "C1QA", "C1QB", "CD68", "TYROBP", "COL1A1", "PECAM1",
    "CAMK2D", "PRKCA", "MAPK1", "MAPK3"
]
duct_m = ["KRT8", "KRT19", "SOX9", "EPCAM", "SPP1", "MMP7", "CLU", "TFF1"]
acin_m = ["PRSS1", "PRSS2", "CPA1", "CPB1", "CTRB1", "CTRB2", "PNLIP", "CELA3A"]

acinar_dfs = []
sample_summary = []

for tb in tarballs:
    fname = os.path.basename(tb)
    sample = fname.replace(".tar.gz", "")
    cond = "AdjNorm" if "AdjNorm" in sample else "PDAC"
    donor = sample.split("_", 1)[1].replace("11A", "11").replace("11B", "11")
    tmpd = tempfile.mkdtemp(prefix="gse155698_")
    try:
        with tarfile.open(tb, "r:gz") as tf:
            tf.extractall(tmpd)
        # Locate filtered_feature_bc_matrix or matrix.mtx(.gz)
        mtx_hits = glob.glob(os.path.join(tmpd, "**", "matrix.mtx*"), recursive=True)
        # Prefer filtered over raw if both exist
        filt = [m for m in mtx_hits if "filtered" in m.lower()]
        mtx_path = filt[0] if filt else (mtx_hits[0] if mtx_hits else None)
        if not mtx_path:
            h5_hits = glob.glob(os.path.join(tmpd, "**", "*filtered*.h5"), recursive=True)
            if h5_hits:
                ad = sc.read_10x_h5(h5_hits[0])
            else:
                print(f"  Skipping {sample}: no 10x matrix found", flush=True)
                continue
        else:
            ad = sc.read_10x_mtx(os.path.dirname(mtx_path), var_names="gene_symbols", cache=False)
        ad.var_names_make_unique()
        X = ad.X.tocsc() if sparse.issparse(ad.X) else sparse.csc_matrix(ad.X)
        umi = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
        n_genes = np.asarray((X > 0).sum(axis=1)).ravel()
        mt_idx = [i for i, g in enumerate(ad.var_names) if g.startswith("MT-")]
        pct_mt = (np.asarray(X[:, mt_idx].sum(axis=1)).ravel() / np.maximum(umi, 1.0)) * 100.0
        qc = (umi >= 500) & (n_genes >= 300) & (pct_mt < 20.0)

        vi = {g: i for i, g in enumerate(ad.var_names)}
        def gg(g):
            return X[:, vi[g]].toarray().ravel().astype(np.float64) if g in vi else np.zeros(ad.n_obs)

        # Strict verified acinar gate (immune-free, stroma-free, endogenous acinar enzyme >= 10 UMI)
        acin_tot = sum(gg(g) for g in ["PRSS1", "CPA1", "CTRB1", "CELA3A"])
        imm_tot = sum(gg(g) for g in ["PTPRC", "C1QA", "C1QB", "CD68"])
        str_tot = sum(gg(g) for g in ["COL1A1", "PECAM1"])
        # Require acinar enzyme expression >= 2% of cell UMI OR >= 10 UMI to exclude ambient-coated ductal/stromal cells
        ac_gate = qc & (acin_tot >= 10) & ((acin_tot / np.maximum(umi, 1.0)) >= 0.01) & (imm_tot == 0) & (str_tot == 0)

        n_qc = int(qc.sum())
        n_ac = int(ac_gate.sum())
        sample_summary.append({
            "Sample": sample, "Donor": donor, "Cond": cond,
            "QC_Cells": n_qc, "Verified_Acinar": n_ac,
            "Acinar_MedUMI": round(float(np.median(umi[ac_gate])), 0) if n_ac > 0 else 0,
            "Acinar_ANO6_CPM": round(float(gg("ANO6")[ac_gate].sum() / umi[ac_gate].sum() * 1e6), 2) if n_ac > 0 else np.nan,
        })
        print(f"  {sample:30s} | QC={n_qc:5d} | Verified Acinar={n_ac:4d}", flush=True)

        if n_ac > 0:
            sub = pd.DataFrame({
                "Sample": sample, "Donor": donor, "Cond": cond,
                "UMI": umi[ac_gate], "pct_mt": pct_mt[ac_gate]
            })
            for g in keep_genes:
                sub[g] = gg(g)[ac_gate]
            acinar_dfs.append(sub)
    except Exception as ex:
        print(f"  Error on {sample}: {ex}", flush=True)
    finally:
        shutil.rmtree(tmpd, ignore_errors=True)

df_sum = pd.DataFrame(sample_summary)
print("\n=================================================================")
print("1. GSE155698 PER-SAMPLE VERIFIED ACINAR SUMMARY")
print("=================================================================")
print(df_sum.to_string(index=False))
df_sum.to_csv(f"{out_dir}/gse155698_sample_acinar_summary.csv", index=False)

ac = pd.concat(acinar_dfs, ignore_index=True)
print(f"\nTotal Verified Immune-Free Acinar Cells in GSE155698: {len(ac)} "
      f"(AdjNorm={(ac['Cond']=='AdjNorm').sum()}, PDAC={(ac['Cond']=='PDAC').sum()})")

# Compute non-circular ADM score
umi = ac["UMI"].values
ac["ADM_Raw"] = (
    np.mean([np.log1p(ac[g].values / umi * 1e4) for g in duct_m], axis=0)
    - np.mean([np.log1p(ac[g].values / umi * 1e4) for g in acin_m], axis=0)
)

print("\n=================================================================")
print("2. WITHIN-DONOR 10-DECILE ADM WAVE IN GSE155698 (DONORS >= 100 ACINAR)")
print("=================================================================")
per_d, valid_donors = [], []
for dn, sub in ac.groupby("Donor"):
    if len(sub) < 100:
        continue
    valid_donors.append(dn)
    sub = sub.copy()
    lu = np.log1p(sub["UMI"].values)
    sl, ic = np.polyfit(lu, sub["ADM_Raw"].values, 1)
    sub["ADM_Resid"] = sub["ADM_Raw"].values - (sl * lu + ic)
    sub["Dec"] = pd.qcut(sub["ADM_Resid"], 10, labels=False)
    for d in range(10):
        g = sub[sub["Dec"] == d]
        tot = g["UMI"].sum()
        per_d.append({
            "Donor": dn, "Cond": g["Cond"].iloc[0], "Dec": d, "Cells": len(g),
            "Med_UMI": float(g["UMI"].median()),
            "ANO6_CPM": float(g["ANO6"].sum() / tot * 1e6),
            "ANO6_Det%": float((g["ANO6"] > 0).mean() * 100),
            "EGR1_CPM": float(g["EGR1"].sum() / tot * 1e6),
            "CAMK2D_CPM": float(g["CAMK2D"].sum() / tot * 1e6),
            "PRKCA_CPM": float(g["PRKCA"].sum() / tot * 1e6),
            "KRT19_CPM": float(g["KRT19"].sum() / tot * 1e6),
        })

df_pd = pd.DataFrame(per_d)
agg = df_pd.groupby("Dec").agg(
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
print(f"Qualifying donors (>=100 verified acinar cells): n={len(valid_donors)} -> {valid_donors}")
print(agg.round(2).to_string(index=False))
rho, prho = stats.spearmanr(agg["Dec"], agg["ANO6_CPM_Mean"])
d0 = df_pd[df_pd["Dec"] == 0].set_index("Donor")["ANO6_CPM"]
d9 = df_pd[df_pd["Dec"] == 9].set_index("Donor")["ANO6_CPM"]
t_p, p_p = stats.ttest_rel(d9, d0)
print(f"Peak/D0 ANO6 CPM: {agg['ANO6_CPM_Mean'].max()/max(agg['ANO6_CPM_Mean'].iloc[0],0.1):.2f}x | "
      f"Spearman rho={rho:+.3f} (P={prho:.3e}) | Paired D9 vs D0 across {len(valid_donors)} donors: t={t_p:+.2f}, P={p_p:.4f}")
agg.to_csv(f"{out_dir}/gse155698_within_donor_10deciles.csv", index=False)

print("\n=================================================================")
print("3. INDEPENDENT HC3 CIRCUIT REPLICATION IN GSE155698 (BH-FDR)")
print("=================================================================")
def hc3_ols(y, X_mat):
    XtX_inv = np.linalg.pinv(X_mat.T @ X_mat)
    beta = XtX_inv @ (X_mat.T @ y)
    resid = y - X_mat @ beta
    h = np.clip(np.sum((X_mat @ XtX_inv) * X_mat, axis=1), 0, 0.9999)
    meat = (X_mat.T * ((resid / (1.0 - h)) ** 2)) @ X_mat
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tv = beta / se
    pv = 2.0 * stats.t.sf(np.abs(tv), df=len(y) - X_mat.shape[1])
    return beta[0], tv[0], pv[0]

cov = pd.DataFrame({"intercept": 1.0, "log_umi": np.log1p(umi), "pct_mt": ac["pct_mt"].values,
                    "is_pdac": (ac["Cond"] == "PDAC").astype(float).values})
for dn in sorted(ac["Donor"].unique())[1:]:
    cov[f"dn_{dn}"] = (ac["Donor"] == dn).astype(float).values
C_base = cov.values
lg = {g: np.log1p(ac[g].values / umi * 1e4)
      for g in ["ANO6","EGR1","KRT8","KRT19","SOX9","SPP1","CAMK2D","PRKCA","MAPK1","MAPK3"]}

erows = []
for s, t in [("ANO6","EGR1"),("ANO6","KRT8"),("ANO6","KRT19"),("ANO6","SOX9"),("ANO6","SPP1"),
             ("CAMK2D","ANO6"),("PRKCA","ANO6"),("MAPK1","ANO6"),("MAPK3","ANO6")]:
    b, tv, pv = hc3_ols(lg[t], np.column_stack([lg[s], C_base]))
    pos_d, tot_d = 0, 0
    for dn in valid_donors:
        dm = (ac["Donor"] == dn).values
        tot_d += 1
        cd = np.column_stack([np.ones(dm.sum()), np.log1p(umi[dm]), ac["pct_mt"].values[dm]])
        bd, _, _ = hc3_ols(lg[t][dm], np.column_stack([lg[s][dm], cd]))
        if bd > 0: pos_d += 1
    erows.append({"Edge": f"{s} -> {t}", "Beta_HC3": round(float(b), 5),
                  "t_stat": round(float(tv), 3), "P_raw": float(pv),
                  "Donors_Pos": f"{pos_d}/{tot_d}"})
df_e = pd.DataFrame(erows)
p = df_e["P_raw"].values
ord_i = np.argsort(p)
q_s = np.minimum.accumulate((p[ord_i] * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
q = np.empty(len(p)); q[ord_i] = np.clip(q_s, 0, 1)
df_e["FDR_BH"] = q
df_e["P_raw"] = df_e["P_raw"].map(lambda x: f"{x:.3e}")
df_e["FDR_BH"] = df_e["FDR_BH"].map(lambda x: f"{x:.3e}")
print(df_e.to_string(index=False))
df_e.to_csv(f"{out_dir}/gse155698_hc3_circuit.csv", index=False)
