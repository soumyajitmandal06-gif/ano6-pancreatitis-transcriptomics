import os, glob, warnings
import numpy as np
import pandas as pd
from scipy import io as sp_io, stats

warnings.filterwarnings("ignore")
base = "data_raw/human/GSE229413_donors"
out_dir = "human_arm/results/gse229413"
os.makedirs(out_dir, exist_ok=True)

print("=================================================================")
print("1. LOAD GSE229413 METADATA & SOUPX MATRIX (44,019 CELLS)")
print("=================================================================")
# Standard R write.table format: header has 12 cols, body has 13 cols (first col is barcode rowname)
meta = pd.read_csv(os.path.join(base, "metadata.txt"), sep=r"\s+", quotechar='"')
barcodes = pd.read_csv(os.path.join(base, "barcodes.tsv.gz"), header=None, sep="\t")[0].astype(str).values
features_df = pd.read_csv(os.path.join(base, "features.tsv.gz"), header=None, sep="\t")
genes = features_df[1].astype(str).values if features_df.shape[1] >= 2 else features_df[0].astype(str).values

meta = meta.reindex(barcodes)
print(f"Metadata shape: {meta.shape} | Missing barcode matches: {meta['cell_types'].isna().sum()}")
print("\nCell types:")
print(meta["cell_types"].value_counts())
print("\nDonors x Lesion status:")
print(pd.crosstab(meta["patient_id"], meta["lesion"].fillna("NA")))

soupx_files = glob.glob(os.path.join(base, "*soupX*mtx.gz")) + glob.glob(os.path.join(base, "*soupx*mtx.gz"))
print(f"\nLoading SoupX matrix: {soupx_files[0]}", flush=True)
X_sx = sp_io.mmread(soupx_files[0]).T.tocsc()  # cells x genes
print(f"SoupX matrix shape (cells x genes): {X_sx.shape}", flush=True)

gene_idx = {}
for i, g in enumerate(genes):
    if g not in gene_idx:
        gene_idx[g] = i

def get_g(mat, g, mask=None):
    if g not in gene_idx:
        return np.zeros(mat.shape[0] if mask is None else int(mask.sum()), dtype=np.float64)
    col = mat[:, gene_idx[g]].toarray().ravel().astype(np.float64)
    return col if mask is None else col[mask]

tot_umi = np.asarray(X_sx.sum(axis=1)).ravel().astype(np.float64)
mt_idx = [i for i, g in enumerate(genes) if g.startswith("MT-")]
pct_mt = (np.asarray(X_sx[:, mt_idx].sum(axis=1)).ravel() / np.maximum(tot_umi, 1.0)) * 100.0

print("\n=================================================================")
print("2. SOUPX HEALTHY ORGAN-DONOR LINEAGE AUDIT (ANO6 & MYELOID SOUP)")
print("=================================================================")
lrows = []
for ct, grp in meta.groupby("cell_types"):
    m = (meta["cell_types"] == ct).values
    if m.sum() < 50:
        continue
    u = tot_umi[m]
    ano6 = get_g(X_sx, "ANO6", m)
    lrows.append({
        "CellType": str(ct), "Cells": int(m.sum()),
        "Med_UMI": round(float(np.median(u)), 0),
        "ANO6_Det%": round(float((ano6 > 0).mean() * 100), 2),
        "ANO6_CPM": round(float(ano6.sum() / np.maximum(u.sum(), 1.0) * 1e6), 2),
        "C1QA_Det%": round(float((get_g(X_sx, "C1QA", m) > 0).mean() * 100), 2),
        "PTPRC_Det%": round(float((get_g(X_sx, "PTPRC", m) > 0).mean() * 100), 2),
        "PRSS1_Det%": round(float((get_g(X_sx, "PRSS1", m) > 0).mean() * 100), 2),
        "KRT19_Det%": round(float((get_g(X_sx, "KRT19", m) > 0).mean() * 100), 2),
    })
df_lin = pd.DataFrame(lrows).sort_values("Cells", ascending=False)
print(df_lin.to_string(index=False))
df_lin.to_csv(f"{out_dir}/gse229413_donor_lineage_soupx_audit.csv", index=False)

print("\n=================================================================")
print("3. VERIFIED HEALTHY ORGAN-DONOR ACINAR BASELINE & 10-DECILE ADM WAVE")
print("=================================================================")
ac_mask = meta["cell_types"].astype(str).str.contains("acinar", case=False, na=False).values
acin_e = sum(get_g(X_sx, g, ac_mask) for g in ["PRSS1", "CPA1", "CTRB1", "CELA3A"])
imm_e = sum(get_g(X_sx, g, ac_mask) for g in ["PTPRC", "C1QA", "C1QB", "CD68"])
qc_ok = (tot_umi[ac_mask] >= 500) & (pct_mt[ac_mask] < 20.0) & (acin_e > 0) & (imm_e == 0)
v_idx = np.where(ac_mask)[0][qc_ok]
v_mask = np.zeros(len(meta), dtype=bool)
v_mask[v_idx] = True

v_df = meta.iloc[v_idx][["patient_id", "sample_name", "location", "lesion", "cell_types"]].copy().reset_index(drop=True)
v_df["UMI"] = tot_umi[v_mask]
v_df["pct_mt"] = pct_mt[v_mask]
for g in ["ANO6", "EGR1", "KLF6", "RELA", "KRT8", "KRT19", "SOX9", "SPP1",
          "PRSS1", "CPA1", "CAMK2D", "PRKCA", "MAPK1", "MAPK3"]:
    v_df[g] = get_g(X_sx, g, v_mask)

print(f"Verified Healthy Organ-Donor Acinar cells: {len(v_df)} / {ac_mask.sum()}")
d_rows = []
for dn, sub in v_df.groupby("patient_id"):
    tot = sub["UMI"].sum()
    d_rows.append({
        "Donor": str(dn), "Cells": len(sub),
        "Med_UMI": round(float(sub["UMI"].median()), 0),
        "ANO6_Det%": round(float((sub["ANO6"] > 0).mean() * 100), 2),
        "ANO6_CPM": round(float(sub["ANO6"].sum() / tot * 1e6), 2),
        "EGR1_CPM": round(float(sub["EGR1"].sum() / tot * 1e6), 2),
        "KRT19_CPM": round(float(sub["KRT19"].sum() / tot * 1e6), 2),
    })
df_dn = pd.DataFrame(d_rows)
print("\n--- Per-Donor Healthy Organ-Donor Acinar Baseline ---")
print(df_dn.to_string(index=False))
print(f"Healthy Donor Mean ANO6_CPM = {df_dn['ANO6_CPM'].mean():.2f} (SD={df_dn['ANO6_CPM'].std():.2f}), "
      f"Mean Det% = {df_dn['ANO6_Det%'].mean():.2f}%")
df_dn.to_csv(f"{out_dir}/gse229413_healthy_acinar_per_donor.csv", index=False)

# UMI-residualized ADM score & 10-decile wave
duct_m = [g for g in ["KRT8", "KRT19", "SOX9", "EPCAM", "SPP1", "MMP7", "CLU", "TFF1"] if g in gene_idx]
acin_m = [g for g in ["PRSS1", "PRSS2", "CPA1", "CPB1", "CTRB1", "CTRB2", "PNLIP", "CELA3A"] if g in gene_idx]
umi = v_df["UMI"].values
log_umi = np.log1p(umi)
raw_adm = (
    np.mean([np.log1p(get_g(X_sx, g, v_mask) / umi * 1e4) for g in duct_m], axis=0)
    - np.mean([np.log1p(get_g(X_sx, g, v_mask) / umi * 1e4) for g in acin_m], axis=0)
)
sl, ic = np.polyfit(log_umi, raw_adm, 1)
v_df["ADM_Resid"] = raw_adm - (sl * log_umi + ic)
v_df["Dec"] = pd.qcut(v_df["ADM_Resid"], 10, labels=False)

dec_rows = []
for d in range(10):
    sub = v_df[v_df["Dec"] == d]
    tot = sub["UMI"].sum()
    dec_rows.append({
        "Dec": d, "Cells": len(sub), "Med_UMI": round(float(sub["UMI"].median()), 0),
        "PRSS1_Det%": round(float((sub["PRSS1"] > 0).mean() * 100), 1),
        "ANO6_Det%": round(float((sub["ANO6"] > 0).mean() * 100), 2),
        "ANO6_CPM": round(float(sub["ANO6"].sum() / tot * 1e6), 2),
        "EGR1_CPM": round(float(sub["EGR1"].sum() / tot * 1e6), 2),
        "CAMK2D_CPM": round(float(sub["CAMK2D"].sum() / tot * 1e6), 2),
        "PRKCA_CPM": round(float(sub["PRKCA"].sum() / tot * 1e6), 2),
    })
df_dec = pd.DataFrame(dec_rows)
print("\n--- UMI-Residualized 10-Decile Wave in GSE229413 Healthy Donor Acinar ---")
print(df_dec.to_string(index=False))
rho, prho = stats.spearmanr(df_dec["Dec"], df_dec["ANO6_CPM"])
print(f"Healthy Donor Peak/D0 ANO6 CPM: {df_dec['ANO6_CPM'].max()/max(df_dec['ANO6_CPM'].iloc[0],0.1):.2f}x | "
      f"Spearman rho={rho:+.3f} (P={prho:.3e})")
df_dec.to_csv(f"{out_dir}/gse229413_healthy_acinar_10deciles.csv", index=False)

# Per-donor replication inside GSE229413
print("\n--- Per-Donor Within-Donor ADM Wave Replication in GSE229413 ---")
pd_rows = []
for dn, sub in v_df.groupby("patient_id"):
    if len(sub) < 100:
        continue
    sub = sub.copy()
    sub["Q"] = pd.qcut(sub["ADM_Resid"], 5, labels=False)
    q_cpms = [sub[sub["Q"] == q]["ANO6"].sum() / sub[sub["Q"] == q]["UMI"].sum() * 1e6 for q in range(5)]
    rd, pd_v = stats.spearmanr(range(5), q_cpms)
    pd_rows.append({"Donor": str(dn), "Cells": len(sub), "Q0_CPM": round(q_cpms[0], 2),
                    "Q4_CPM": round(q_cpms[4], 2), "Q4/Q0_Fold": round(q_cpms[4]/max(q_cpms[0], 0.1), 2),
                    "Spearman_rho": round(rd, 3), "P_val": round(pd_v, 4)})
df_pdr = pd.DataFrame(pd_rows)
print(df_pdr.to_string(index=False))
df_pdr.to_csv(f"{out_dir}/gse229413_per_donor_adm_replication.csv", index=False)

# HC3 Circuit Replication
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

cov = pd.DataFrame({"intercept": 1.0, "log_umi": log_umi, "pct_mt": v_df["pct_mt"].values})
for dn in sorted(v_df["patient_id"].unique())[1:]:
    cov[f"dn_{dn}"] = (v_df["patient_id"] == dn).astype(float).values
C_base = cov.values
lg = {g: np.log1p(v_df[g].values / umi * 1e4)
      for g in ["ANO6", "EGR1", "KRT8", "KRT19", "SOX9", "SPP1", "CAMK2D", "PRKCA", "MAPK1", "MAPK3"]}

print("\n--- Independent HC3 Circuit Replication in GSE229413 Healthy Donors (BH-FDR) ---")
erows = []
for s, t in [("ANO6","EGR1"),("ANO6","KRT8"),("ANO6","KRT19"),("ANO6","SOX9"),("ANO6","SPP1"),
             ("CAMK2D","ANO6"),("PRKCA","ANO6"),("MAPK1","ANO6"),("MAPK3","ANO6")]:
    b, tv, pv = hc3_ols(lg[t], np.column_stack([lg[s], C_base]))
    pos_d, tot_d = 0, 0
    for dn in sorted(v_df["patient_id"].unique()):
        dm = (v_df["patient_id"] == dn).values
        if dm.sum() < 100: continue
        tot_d += 1
        cd = np.column_stack([np.ones(dm.sum()), log_umi[dm], v_df["pct_mt"].values[dm]])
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
df_e.to_csv(f"{out_dir}/gse229413_healthy_hc3_circuit.csv", index=False)
