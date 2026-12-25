import os, glob, warnings
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io as sp_io, sparse, stats

warnings.filterwarnings("ignore")
out_dir = "human_arm/results/final_meta"
os.makedirs(out_dir, exist_ok=True)

duct_m = ["KRT8", "KRT19", "SOX9", "EPCAM", "SPP1", "MMP7", "CLU", "TFF1"]
acin_m = ["PRSS1", "PRSS2", "CPA1", "CPB1", "CTRB1", "CTRB2", "PNLIP", "CELA3A"]
circuit_genes = ["ANO6", "EGR1", "KRT8", "KRT19", "SOX9", "SPP1", "CAMK2D", "PRKCA", "MAPK1", "MAPK3"]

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
    return float(beta[0]), float(se[0]), float(tv[0]), float(pv[0])

def dl_meta(betas, ses):
    b, se = np.asarray(betas, float), np.asarray(ses, float)
    vi = se ** 2
    wi = 1.0 / vi
    b_fe = np.sum(wi * b) / np.sum(wi)
    Q = np.sum(wi * (b - b_fe) ** 2)
    df = len(b) - 1
    C = np.sum(wi) - np.sum(wi ** 2) / np.sum(wi)
    tau2 = max(0.0, (Q - df) / C) if df > 0 else 0.0
    w_re = 1.0 / (vi + tau2)
    b_re = np.sum(w_re * b) / np.sum(w_re)
    se_re = np.sqrt(1.0 / np.sum(w_re))
    z = b_re / se_re
    p = 2.0 * stats.norm.sf(abs(z))
    I2 = max(0.0, (Q - df) / Q * 100) if Q > 0 and df > 0 else 0.0
    return b_re, se_re, z, p, I2

def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    q_s = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty(len(p)); q[o] = np.clip(q_s, 0, 1)
    return q

# --- UNIFIED EXTRACTION FOR COHORT 1 (GSE212966) & COHORT 2 (GSE229413) ---
def load_gse212966():
    ad = sc.read_h5ad("data_raw/human/gse212966_verified_clean.h5ad")
    X = ad.X.tocsc() if sparse.issparse(ad.X) else sparse.csc_matrix(ad.X)
    vi = {g: i for i, g in enumerate(ad.var_names)}
    def gg(g, m): return X[:, vi[g]].toarray().ravel()[m].astype(np.float64) if g in vi else np.zeros(m.sum())
    ac_m = (ad.obs["Clean_Lineage"] == "Acinar").values
    umi_ac = ad.obs.loc[ac_m, "total_counts"].values.astype(np.float64)
    mt_ac = ad.obs.loc[ac_m, "pct_counts_mt"].values.astype(np.float64)
    acin_t = sum(gg(g, ac_m) for g in ["PRSS1","CPA1","CTRB1","CELA3A"])
    imm_t = sum(gg(g, ac_m) for g in ["PTPRC","C1QA","C1QB","CD68"])
    str_t = sum(gg(g, ac_m) for g in ["COL1A1","PECAM1"])
    keep = (umi_ac >= 500) & (mt_ac < 20.0) & (acin_t >= 10) & (imm_t == 0) & (str_t == 0)
    m = np.zeros(ad.n_obs, dtype=bool); m[np.where(ac_m)[0][keep]] = True
    df = pd.DataFrame({"Cohort": "GSE212966", "Donor": "G21_" + ad.obs.loc[m, "Donor"].astype(str).values,
                       "UMI": ad.obs.loc[m, "total_counts"].values, "pct_mt": ad.obs.loc[m, "pct_counts_mt"].values})
    df["ADM_Raw"] = np.mean([np.log1p(gg(g, m)/df["UMI"].values*1e4) for g in duct_m if g in vi], axis=0) - \
                    np.mean([np.log1p(gg(g, m)/df["UMI"].values*1e4) for g in acin_m if g in vi], axis=0)
    for g in circuit_genes: df[g] = gg(g, m)
    return df

def load_gse229413():
    base = "data_raw/human/GSE229413_donors"
    meta = pd.read_csv(os.path.join(base, "metadata.txt"), sep=r"\s+", quotechar='"')
    bcs = pd.read_csv(os.path.join(base, "barcodes.tsv.gz"), header=None, sep="\t")[0].astype(str).values
    fdf = pd.read_csv(os.path.join(base, "features.tsv.gz"), header=None, sep="\t")
    genes = fdf[1].astype(str).values if fdf.shape[1] >= 2 else fdf[0].astype(str).values
    meta = meta.reindex(bcs)
    X = sp_io.mmread(glob.glob(os.path.join(base, "*soupX*mtx.gz"))[0]).T.tocsc()
    vi = {}
    for i, g in enumerate(genes):
        if g not in vi: vi[g] = i
    def gg(g, m): return X[:, vi[g]].toarray().ravel()[m].astype(np.float64) if g in vi else np.zeros(m.sum())
    u = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
    mt = np.asarray(X[:, [i for i, g in enumerate(genes) if g.startswith("MT-")]].sum(axis=1)).ravel() / np.maximum(u, 1.0) * 100.0
    ac_m = meta["cell_types"].astype(str).str.contains("acinar", case=False, na=False).values
    acin_t = sum(gg(g, ac_m) for g in ["PRSS1","CPA1","CTRB1","CELA3A"])
    imm_t = sum(gg(g, ac_m) for g in ["PTPRC","C1QA","C1QB","CD68"])
    str_t = sum(gg(g, ac_m) for g in ["COL1A1","PECAM1"])
    keep = (u[ac_m] >= 500) & (mt[ac_m] < 20.0) & (acin_t >= 10) & (imm_t == 0) & (str_t == 0)
    m = np.zeros(len(meta), dtype=bool); m[np.where(ac_m)[0][keep]] = True
    df = pd.DataFrame({"Cohort": "GSE229413", "Donor": "G22_" + meta["patient_id"].astype(str).values[m],
                       "UMI": u[m], "pct_mt": mt[m]})
    df["ADM_Raw"] = np.mean([np.log1p(gg(g, m)/df["UMI"].values*1e4) for g in duct_m if g in vi], axis=0) - \
                    np.mean([np.log1p(gg(g, m)/df["UMI"].values*1e4) for g in acin_m if g in vi], axis=0)
    for g in circuit_genes: df[g] = gg(g, m)
    return df

print("Loading harmonized GSE212966 & GSE229413...", flush=True)
df21 = load_gse212966()
df22 = load_gse229413()
print(f"  Harmonized GSE212966 verified acinar: {len(df21)}")
print(f"  Harmonized GSE229413 verified acinar: {len(df22)}")

# Cubic UMI-residualized within-donor deciles
def cubic_within_donor(df, label):
    rows = []
    for dn, sub in df.groupby("Donor"):
        if len(sub) < 100: continue
        sub = sub.copy()
        lu = np.log1p(sub["UMI"].values)
        poly = np.poly1d(np.polyfit(lu, sub["ADM_Raw"].values, 3))
        sub["ADM_C3"] = sub["ADM_Raw"].values - poly(lu)
        sub["Dec"] = pd.qcut(sub["ADM_C3"], 10, labels=False)
        for d in range(10):
            g = sub[sub["Dec"] == d]
            tot = g["UMI"].sum()
            rows.append({
                "Cohort": label, "Donor": dn, "Dec": d,
                "Med_UMI": float(g["UMI"].median()),
                "ANO6_CPM": float(g["ANO6"].sum() / tot * 1e6),
                "EGR1_CPM": float(g["EGR1"].sum() / tot * 1e6),
                "CAMK2D_CPM": float(g["CAMK2D"].sum() / tot * 1e6),
                "PRKCA_CPM": float(g["PRKCA"].sum() / tot * 1e6),
                "KRT19_CPM": float(g["KRT19"].sum() / tot * 1e6),
            })
    return pd.DataFrame(rows)

r21 = cubic_within_donor(df21, "GSE212966")
r22 = cubic_within_donor(df22, "GSE229413")

# Load GSE155698 per-cohort summary already computed + combine HC3
e15 = pd.read_csv("human_arm/results/gse155698/gse155698_hc3_circuit.csv")
# Recompute SE from Beta / t_stat for GSE155698
e15["SE_HC3"] = np.abs(e15["Beta_HC3"] / e15["t_stat"].replace(0, np.nan))

print("\n=================================================================")
print("1. CUBIC UMI-RESIDUALIZED WITHIN-DONOR 10-DECILE CHECK (FLAT UMI?)")
print("=================================================================")
for name, r in [("GSE212966 (n=4 donors)", r21), ("GSE229413 (n=6 donors)", r22)]:
    agg = r.groupby("Dec").agg(
        Med_UMI=("Med_UMI", "mean"),
        ANO6_CPM=("ANO6_CPM", "mean"),
        EGR1_CPM=("EGR1_CPM", "mean"),
        CAMK2D_CPM=("CAMK2D_CPM", "mean"),
        PRKCA_CPM=("PRKCA_CPM", "mean"),
        KRT19_CPM=("KRT19_CPM", "mean"),
    ).reset_index()
    rho_a, p_a = stats.spearmanr(agg["Dec"], agg["ANO6_CPM"])
    rho_u, p_u = stats.spearmanr(agg["Dec"], agg["Med_UMI"])
    d0 = r[r["Dec"]==0].set_index("Donor")["ANO6_CPM"]
    d9 = r[r["Dec"]==9].set_index("Donor")["ANO6_CPM"]
    tp, pp = stats.ttest_rel(d9, d0)
    print(f"\n--- {name} ---")
    print(agg.round(2).to_string(index=False))
    print(f"  ANO6_CPM D9/D0={agg['ANO6_CPM'].iloc[-1]/agg['ANO6_CPM'].iloc[0]:.2f}x | "
          f"Dec-vs-ANO6 rho={rho_a:+.3f} (P={p_a:.3e}) | Dec-vs-UMI rho={rho_u:+.3f} (P={p_u:.3f}) | Paired D9-D0 t={tp:+.2f} (P={pp:.4f})")

# Combined 10-donor (GSE212966 + GSE229413) paired D9 vs D0 test
r_all = pd.concat([r21, r22], ignore_index=True)
d0_all = r_all[r_all["Dec"]==0].set_index("Donor")["ANO6_CPM"]
d9_all = r_all[r_all["Dec"]==9].set_index("Donor")["ANO6_CPM"]
t_10, p_10 = stats.ttest_rel(d9_all, d0_all)
w_10, pw_10 = stats.wilcoxon(d9_all, d0_all)
print(f"\nCombined 10-Donor Paired D9 vs D0 (GSE212966 + GSE229413, cubic UMI-resid):")
print(f"  Mean D0={d0_all.mean():.2f} -> Mean D9={d9_all.mean():.2f} CPM | Pos donors={(d9_all>d0_all).sum()}/{len(d0_all)} | "
      f"Paired t={t_10:+.2f} (P={p_10:.4f}) | Wilcoxon P={pw_10:.4f}")
r_all.to_csv(f"{out_dir}/cubic_within_donor_deciles_g21_g22.csv", index=False)

print("\n=================================================================")
print("2. 3-COHORT RANDOM-EFFECTS META-ANALYSIS OF HC3 CIRCUIT (21,000+ ACINAR CELLS)")
print("=================================================================")
def run_cohort_hc3(df):
    umi = df["UMI"].values
    cov = pd.DataFrame({"intercept": 1.0, "log_umi": np.log1p(umi), "pct_mt": df["pct_mt"].values})
    for dn in sorted(df["Donor"].unique())[1:]:
        cov[f"d_{dn}"] = (df["Donor"] == dn).astype(float).values
    C = cov.values
    lg = {g: np.log1p(df[g].values / umi * 1e4) for g in circuit_genes}
    res = {}
    for s, t in [("ANO6","EGR1"),("ANO6","KRT8"),("ANO6","KRT19"),("ANO6","SOX9"),("ANO6","SPP1"),
                 ("CAMK2D","ANO6"),("PRKCA","ANO6"),("MAPK1","ANO6"),("MAPK3","ANO6")]:
        b, se, tv, pv = hc3_ols(lg[t], np.column_stack([lg[s], C]))
        res[f"{s} -> {t}"] = (b, se, pv)
    return res

hc21 = run_cohort_hc3(df21)
hc22 = run_cohort_hc3(df22)
hc15 = {row["Edge"]: (row["Beta_HC3"], row["SE_HC3"], float(row["P_raw"])) for _, row in e15.iterrows()}

mrows = []
for edge in hc21.keys():
    b_list = [hc21[edge][0], hc22[edge][0], hc15[edge][0]]
    se_list = [hc21[edge][1], hc22[edge][1], hc15[edge][1]]
    b_re, se_re, z, p, I2 = dl_meta(b_list, se_list)
    mrows.append({
        "Edge": edge,
        "G21_Beta": round(b_list[0], 4), "G22_Beta": round(b_list[1], 4), "G15_Beta": round(b_list[2], 4),
        "Meta_Beta": round(b_re, 4), "Meta_SE": round(se_re, 4),
        "Meta_Z": round(z, 2), "Meta_P": p, "I2_%": round(I2, 1)
    })
df_m = pd.DataFrame(mrows)
df_m["Meta_FDR"] = bh_fdr(df_m["Meta_P"].values)
df_m["Meta_P"] = df_m["Meta_P"].map(lambda x: f"{x:.3e}")
df_m["Meta_FDR"] = df_m["Meta_FDR"].map(lambda x: f"{x:.3e}")
print(df_m.to_string(index=False))
df_m.to_csv(f"{out_dir}/human_3cohort_hc3_meta_analysis.csv", index=False)
