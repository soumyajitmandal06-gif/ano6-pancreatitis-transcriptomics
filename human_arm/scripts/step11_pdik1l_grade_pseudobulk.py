import os, glob, warnings
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import io as sp_io, sparse, stats

warnings.filterwarnings("ignore")
out_dir = "human_arm/results/pdik1l_grade_pb"
os.makedirs(out_dir, exist_ok=True)

duct_m = ["KRT8", "KRT19", "SOX9", "EPCAM", "SPP1", "MMP7", "CLU", "TFF1"]
acin_m = ["PRSS1", "PRSS2", "CPA1", "CPB1", "CTRB1", "CTRB2", "PNLIP", "CELA3A"]
prolif_m = ["MKI67", "TOP2A", "PCNA", "CDK1", "CCNB1", "BIRC5"]
upr_m = ["HSPA5", "XBP1", "DDIT3", "ATF4", "ERN1", "EIF2AK3"]
key_genes = ["ANO6", "EGR1", "KLF6", "RELA", "KRT8", "KRT19", "SOX9", "SPP1",
             "CAMK2D", "PRKCA", "MAPK1", "MAPK3"]

def bh_fdr(pvals):
    p = np.asarray(pvals, float)
    o = np.argsort(p)
    q_s = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    q = np.empty(len(p)); q[o] = np.clip(q_s, 0, 1)
    return q

def hodges_lehmann_ci(diffs, alpha=0.05):
    d = np.asarray(diffs, float)
    n = len(d)
    walsh = np.sort([(d[i] + d[j]) / 2.0 for i in range(n) for j in range(i, n)])
    hl = float(np.median(walsh))
    # Bootstrap 95% CI (10,000 resamples, deterministic seed)
    rng = np.random.default_rng(42)
    boots = [np.median(rng.choice(d, size=n, replace=True)) for _ in range(10000)]
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return hl, float(lo), float(hi)

def tmm_norm_factors(count_mat):
    """Pure-Python edgeR-equivalent TMM normalization factors (genes x samples)."""
    Y = np.asarray(count_mat, dtype=np.float64)
    lib = Y.sum(axis=0)
    # Reference sample: 75th percentile closest to mean 75th percentile
    q75 = np.percentile(Y / np.maximum(lib, 1.0), 75, axis=0)
    ref_idx = int(np.argmin(np.abs(q75 - np.mean(q75))))
    f = np.ones(Y.shape[1], dtype=np.float64)
    ref = Y[:, ref_idx]
    lib_ref = lib[ref_idx]
    for j in range(Y.shape[1]):
        if j == ref_idx:
            continue
        obs = Y[:, j]
        lib_obs = lib[j]
        valid = (obs > 0) & (ref > 0)
        if valid.sum() < 50:
            continue
        M = np.log2((obs[valid] / lib_obs) / (ref[valid] / lib_ref))
        A = 0.5 * np.log2((obs[valid] / lib_obs) * (ref[valid] / lib_ref))
        v = (lib_obs - obs[valid]) / (lib_obs * obs[valid]) + (lib_ref - ref[valid]) / (lib_ref * ref[valid])
        # Trim 30% M and 5% A (exact Robinson & Oshlack 2010 defaults)
        m_lo, m_hi = np.percentile(M, [30, 70])
        a_lo, a_hi = np.percentile(A, [5, 95])
        keep = (M >= m_lo) & (M <= m_hi) & (A >= a_lo) & (A <= a_hi) & np.isfinite(v) & (v > 0)
        if keep.sum() > 10:
            w = 1.0 / v[keep]
            f[j] = 2.0 ** (np.sum(w * M[keep]) / np.sum(w))
    # Geometric mean = 1
    f = f / np.exp(np.mean(np.log(f)))
    return f

def build_tmm_log2cpm(pb_counts_df):
    """pb_counts_df: genes x samples raw UMI sums -> TMM-normalized log2(CPM + 0.5)."""
    # Filter genes with total counts >= 10 across pseudobulks for TMM factor estimation
    keep_g = pb_counts_df.sum(axis=1) >= 10
    nf = tmm_norm_factors(pb_counts_df.loc[keep_g].values)
    eff_lib = pb_counts_df.sum(axis=0).values * nf
    cpm = pb_counts_df.values / np.maximum(eff_lib[None, :], 1.0) * 1e6
    return pd.DataFrame(np.log2(cpm + 0.5), index=pb_counts_df.index, columns=pb_counts_df.columns)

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

# =====================================================================
# 1. BUILD DONOR-LEVEL TMM PSEUDOBULKS FOR GSE212966 & GSE229413
# =====================================================================
def process_cohort(cohort_name):
    if cohort_name == "GSE212966":
        ad = sc.read_h5ad("data_raw/human/gse212966_verified_clean.h5ad")
        X = ad.X.tocsc() if sparse.issparse(ad.X) else sparse.csc_matrix(ad.X)
        genes = np.asarray(ad.var_names, dtype=str)
        donors = ad.obs["Donor"].astype(str).values
        lin = ad.obs["Clean_Lineage"].astype(str).values
        umi = ad.obs["total_counts"].values.astype(np.float64)
        mt = ad.obs["pct_counts_mt"].values.astype(np.float64)
        # Standardize lineage names
        lin_map = {"Acinar": "Acinar", "Ductal_Epi": "Ductal_Epi", "Macrophage_Myeloid": "Myeloid",
                   "Stellate_CAF": "Fibroblast_CAF", "Endothelial": "Endothelial", "Lymphoid": "Lymphoid"}
        lin = np.array([lin_map.get(x, x) for x in lin])
    else:
        base = "data_raw/human/GSE229413_donors"
        meta = pd.read_csv(os.path.join(base, "metadata.txt"), sep=r"\s+", quotechar='"')
        bcs = pd.read_csv(os.path.join(base, "barcodes.tsv.gz"), header=None, sep="\t")[0].astype(str).values
        fdf = pd.read_csv(os.path.join(base, "features.tsv.gz"), header=None, sep="\t")
        genes = fdf[1].astype(str).values if fdf.shape[1] >= 2 else fdf[0].astype(str).values
        meta = meta.reindex(bcs)
        X = sp_io.mmread(glob.glob(os.path.join(base, "*soupX*mtx.gz"))[0]).T.tocsc()
        donors = meta["patient_id"].astype(str).values
        raw_ct = meta["cell_types"].astype(str).values
        umi = np.asarray(X.sum(axis=1)).ravel().astype(np.float64)
        mt_i = [i for i, g in enumerate(genes) if g.startswith("MT-")]
        mt = np.asarray(X[:, mt_i].sum(axis=1)).ravel() / np.maximum(umi, 1.0) * 100.0
        lin_map = {"Acinar": "Acinar", "Epithelial": "Ductal_Epi", "Macrophage": "Myeloid",
                   "Fibroblast": "Fibroblast_CAF", "Endothelial": "Endothelial",
                   "B-Cells": "Lymphoid", "CD8": "Lymphoid", "CD4": "Lymphoid", "NK": "Lymphoid",
                   "Endocrine": "Endocrine"}
        lin = np.array([lin_map.get(x, "Other") for x in raw_ct])

    vi = {}
    for i, g in enumerate(genes):
        if g not in vi: vi[g] = i
    def gg(g, m): return X[:, vi[g]].toarray().ravel()[m].astype(np.float64) if g in vi else np.zeros(m.sum())

    # Verified Acinar split into Mature Acinar (Bottom 30% cubic-resid ADM) vs ADM-Acinar (Top 30%)
    state = lin.copy()
    ac_idx_all = np.where(lin == "Acinar")[0]
    acin_t = sum(gg(g, lin == "Acinar") for g in ["PRSS1","CPA1","CTRB1","CELA3A"])
    imm_t = sum(gg(g, lin == "Acinar") for g in ["PTPRC","C1QA","C1QB","CD68"])
    str_t = sum(gg(g, lin == "Acinar") for g in ["COL1A1","PECAM1"])
    v_ac = (umi[ac_idx_all] >= 500) & (mt[ac_idx_all] < 20.0) & (acin_t >= 10) & (imm_t == 0) & (str_t == 0)
    # Mark unverified acinar as Excluded so they never pollute pseudobulks
    state[ac_idx_all[~v_ac]] = "Excluded"
    v_idx = ac_idx_all[v_ac]

    # Within-donor cubic UMI-residualized ADM split + Proliferation & UPR scores
    v_mask = np.zeros(len(lin), dtype=bool); v_mask[v_idx] = True
    u_v = umi[v_mask]
    adm_raw = np.mean([np.log1p(gg(g, v_mask)/u_v*1e4) for g in duct_m if g in vi], axis=0) - \
              np.mean([np.log1p(gg(g, v_mask)/u_v*1e4) for g in acin_m if g in vi], axis=0)
    prolif_sc = np.mean([np.log1p(gg(g, v_mask)/u_v*1e4) for g in prolif_m if g in vi], axis=0)
    upr_sc = np.mean([np.log1p(gg(g, v_mask)/u_v*1e4) for g in upr_m if g in vi], axis=0)

    v_donors = donors[v_mask]
    for dn in np.unique(v_donors):
        dm = v_donors == dn
        if dm.sum() < 150:
            state[v_idx[dm]] = "Excluded"
            continue
        lu = np.log1p(u_v[dm])
        resid = adm_raw[dm] - np.poly1d(np.polyfit(lu, adm_raw[dm], 3))(lu)
        q30, q70 = np.percentile(resid, [30, 70])
        sub_idx = v_idx[dm]
        state[sub_idx[resid <= q30]] = "Mature_Acinar"
        state[sub_idx[(resid > q30) & (resid < q70)]] = "Mid_Acinar"
        state[sub_idx[resid >= q70]] = "ADM_Acinar"

    # Build donor x state raw pseudobulk matrix (>=50 cells gate, PDIK1L standard)
    pb_cols, pb_meta = {}, []
    target_states = ["Mature_Acinar", "Mid_Acinar", "ADM_Acinar", "Ductal_Epi",
                     "Myeloid", "Fibroblast_CAF", "Endothelial", "Lymphoid"]
    for dn in sorted(np.unique(donors)):
        for st in target_states:
            m = (donors == dn) & (state == st) & (umi >= 500) & (mt < 20.0)
            if m.sum() >= 50:
                col_id = f"{cohort_name}__{dn}__{st}"
                pb_cols[col_id] = np.asarray(X[m].sum(axis=0)).ravel().astype(np.float64)
                pb_meta.append({"Col": col_id, "Cohort": cohort_name, "Donor": dn, "State": st, "Cells": int(m.sum())})

    pb_raw = pd.DataFrame(pb_cols, index=genes)
    # Deduplicate gene symbols if needed
    pb_raw = pb_raw[~pb_raw.index.duplicated(keep="first")]
    pb_tmm = build_tmm_log2cpm(pb_raw)
    df_meta = pd.DataFrame(pb_meta)
    for g in key_genes:
        df_meta[g] = [float(pb_tmm.loc[g, c]) if g in pb_tmm.index else np.nan for c in df_meta["Col"]]

    # Confounder-adjusted HC3 check (Proliferation + UPR adjusted, PDIK1L Fig 2B spirit)
    cov_base = pd.DataFrame({"intercept": 1.0, "log_umi": np.log1p(u_v), "pct_mt": mt[v_mask]})
    for dn in sorted(np.unique(v_donors))[1:]:
        cov_base[f"d_{dn}"] = (v_donors == dn).astype(float)
    cov_adj = cov_base.copy()
    cov_adj["prolif"] = prolif_sc
    cov_adj["upr"] = upr_sc
    y_ano6 = np.log1p(gg("ANO6", v_mask) / u_v * 1e4)
    # ADM score -> ANO6 unadjusted vs prolif+UPR adjusted
    b_un, se_un, t_un, p_un = hc3_ols(y_ano6, np.column_stack([adm_raw, cov_base.values]))
    b_ad, se_ad, t_ad, p_ad = hc3_ols(y_ano6, np.column_stack([adm_raw, cov_adj.values]))
    # ANO6 -> EGR1 unadjusted vs prolif+UPR adjusted
    y_egr1 = np.log1p(gg("EGR1", v_mask) / u_v * 1e4)
    be_un, _, te_un, pe_un = hc3_ols(y_egr1, np.column_stack([y_ano6, cov_base.values]))
    be_ad, _, te_ad, pe_ad = hc3_ols(y_egr1, np.column_stack([y_ano6, cov_adj.values]))
    conf_info = {
        "Cohort": cohort_name, "Cells": int(v_mask.sum()),
        "ADM_to_ANO6_Unadj_B": round(b_un, 4), "ADM_to_ANO6_Unadj_P": f"{p_un:.2e}",
        "ADM_to_ANO6_ProlifUPR_B": round(b_ad, 4), "ADM_to_ANO6_ProlifUPR_P": f"{p_ad:.2e}",
        "ANO6_to_EGR1_Unadj_B": round(be_un, 4), "ANO6_to_EGR1_Unadj_P": f"{pe_un:.2e}",
        "ANO6_to_EGR1_ProlifUPR_B": round(be_ad, 4), "ANO6_to_EGR1_ProlifUPR_P": f"{pe_ad:.2e}",
    }
    return df_meta, conf_info

print("Building TMM-normalized donor pseudobulks (PDIK1L standard)...", flush=True)
pb21, conf21 = process_cohort("GSE212966")
pb22, conf22 = process_cohort("GSE229413")
pb_all = pd.concat([pb21, pb22], ignore_index=True)
pb_all.to_csv(f"{out_dir}/donor_tmm_log2cpm_pseudobulks.csv", index=False)

print("\n=================================================================")
print("1. DONOR-MATCHED FRIEDMAN TEST ACROSS EPITHELIAL CONTINUUM (PDIK1L FIG 3A)")
print("=================================================================")
for coh, sub in [("GSE212966", pb21), ("GSE229413", pb22), ("Combined (10 Donors)", pb_all)]:
    piv = sub.pivot_table(index=["Cohort", "Donor"], columns="State", values="ANO6")
    cols = ["Mature_Acinar", "ADM_Acinar", "Ductal_Epi"]
    piv_c = piv.dropna(subset=cols)
    stat_f, p_f = stats.friedmanchisquare(piv_c["Mature_Acinar"], piv_c["ADM_Acinar"], piv_c["Ductal_Epi"])
    diffs = (piv_c["ADM_Acinar"] - piv_c["Mature_Acinar"]).values
    hl, lo, hi = hodges_lehmann_ci(diffs)
    _, p_w = stats.wilcoxon(diffs)
    # Leave-one-donor-out range of HL estimate
    lodo = [hodges_lehmann_ci(np.delete(diffs, i))[0] for i in range(len(diffs))]
    print(f"\n--- {coh} (n={len(piv_c)} matched donors, >=50 cells/state) ---")
    print(f"  Medians [log2(TMM CPM+0.5)]: Mature_Acinar={piv_c['Mature_Acinar'].median():.2f} | "
          f"ADM_Acinar={piv_c['ADM_Acinar'].median():.2f} | Ductal_Epi={piv_c['Ductal_Epi'].median():.2f}")
    print(f"  Donor-matched Friedman test: chi2={stat_f:.2f}, P={p_f:.3e}")
    print(f"  Paired ADM - Mature: HL={hl:+.3f} log2 units (95% CI [{lo:+.3f}, {hi:+.3f}], "
          f"{2**hl:.2f}x fold), pos={(diffs>0).sum()}/{len(diffs)}, Wilcoxon P={p_w:.4f}")
    print(f"  Leave-one-donor-out HL range: [{min(lodo):+.3f}, {max(lodo):+.3f}]")

print("\n=================================================================")
print("2. WITHIN-DONOR TME COMPARTMENT CONTRAST: Mature_Acinar vs ALL (PDIK1L FIG 4B)")
print("=================================================================")
piv_all = pb_all.pivot_table(index=["Cohort", "Donor"], columns="State", values="ANO6")
crows = []
for comp in ["ADM_Acinar", "Ductal_Epi", "Fibroblast_CAF", "Endothelial", "Myeloid", "Lymphoid"]:
    if comp not in piv_all.columns: continue
    sub = piv_all[["Mature_Acinar", comp]].dropna()
    d = (sub[comp] - sub["Mature_Acinar"]).values
    hl, lo, hi = hodges_lehmann_ci(d)
    _, pw = stats.wilcoxon(d)
    crows.append({"Comparator_vs_MatureAcinar": comp, "N_Donors": len(sub),
                  "HL_Delta_log2": round(hl, 3), "Fold": round(2**hl, 2),
                  "CI95": f"[{lo:+.2f}, {hi:+.2f}]", "P_raw": pw})
df_comp = pd.DataFrame(crows)
df_comp["FDR_BH"] = bh_fdr(df_comp["P_raw"].values)
df_comp["P_raw"] = df_comp["P_raw"].map(lambda x: f"{x:.3e}")
df_comp["FDR_BH"] = df_comp["FDR_BH"].map(lambda x: f"{x:.3e}")
print(df_comp.to_string(index=False))
df_comp.to_csv(f"{out_dir}/within_donor_tme_compartment_contrasts.csv", index=False)

print("\n=================================================================")
print("3. PROLIFERATION & ER-STRESS/UPR ADJUSTED SENSITIVITY (PDIK1L FIG 2B)")
print("=================================================================")
df_conf = pd.DataFrame([conf21, conf22])
print(df_conf.to_string(index=False))
df_conf.to_csv(f"{out_dir}/prolif_upr_adjusted_sensitivity.csv", index=False)

print("\n=================================================================")
print("4. DONOR-LEVEL PSEUDOBULK SPEARMAN CORRELATIONS (PDIK1L FIGS 9E-F / 11E-F)")
print("=================================================================")
ac_pb = pb_all[pb_all["State"].isin(["Mature_Acinar", "Mid_Acinar", "ADM_Acinar"])].copy()
srows = []
for g in ["EGR1", "SOX9", "KRT8", "KRT19", "SPP1", "CAMK2D", "PRKCA", "MAPK1"]:
    r, p = stats.spearmanr(ac_pb["ANO6"], ac_pb[g])
    srows.append({"Gene_vs_ANO6_PB": g, "N_DonorStates": len(ac_pb), "Spearman_rho": round(float(r), 3), "P_raw": float(p)})
df_sp = pd.DataFrame(srows)
df_sp["FDR_BH"] = bh_fdr(df_sp["P_raw"].values)
df_sp["P_raw"] = df_sp["P_raw"].map(lambda x: f"{x:.3e}")
df_sp["FDR_BH"] = df_sp["FDR_BH"].map(lambda x: f"{x:.3e}")
print(df_sp.to_string(index=False))
df_sp.to_csv(f"{out_dir}/donor_pseudobulk_spearman_correlations.csv", index=False)
