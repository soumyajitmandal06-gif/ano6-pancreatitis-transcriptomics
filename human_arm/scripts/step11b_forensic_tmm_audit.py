import os, glob, warnings
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
OUT_DIR = "human_arm/results/pdik1l_grade_pb"
os.makedirs(OUT_DIR, exist_ok=True)

ZYMOGENS = [
    "PRSS1", "PRSS2", "PRSS3", "CPA1", "CPA2", "CPB1",
    "CELA3A", "CELA3B", "CELA2A", "CELA2B", "CTRB1", "CTRB2", "CTRL",
    "PNLIP", "PNLIPRP1", "PNLIPRP2", "AMY2A", "AMY2B", "CLPS", "CEL",
    "PLA2G1B", "REG1A", "REG1B", "REG3A", "SYCN", "GP2"
]
ACINAR_CORE = ["PRSS1", "CPA1", "CTRB1", "CELA3A"]
EXCLUSION = ["PTPRC", "C1QA", "C1QB", "CD68", "COL1A1", "PECAM1"]
ADM_MARKERS = ["SOX9", "KRT19", "KRT8", "KRT18", "SPP1", "EGR1", "CLU", "MMP7"]
PROLIF_GENES = ["MKI67", "TOP2A", "CDK1", "PCNA", "MCM6", "TYMS", "UBE2C", "BIRC5"]
UPR_GENES = ["HSPA5", "DDIT3", "XBP1", "ATF4", "ATF3", "HERPUD1", "DNAJB9", "PPP1R15A"]

POS_CONTROLS = ["ANO6", "EGR1", "SOX9", "KRT19", "KRT8", "SPP1", "CAMK2D", "PRKCA", "MAPK1"]
HK_CONTROLS = ["GAPDH", "ACTB", "RPL13A", "RPLP0", "PPIA", "UBC", "EEF1A1", "TPT1"]

def get_gene_vec(X, var_names, gene):
    idx = np.where(var_names == gene)[0]
    if len(idx) == 0:
        return np.zeros(X.shape[0], dtype=np.float64)
    v = X[:, idx[0]]
    return np.asarray(v.todense()).ravel().astype(np.float64) if sp.issparse(v) else np.asarray(v, dtype=np.float64).ravel()

def sum_genes(X, var_names, genes):
    present = [np.where(var_names == g)[0][0] for g in genes if g in var_names]
    if not present:
        return np.zeros(X.shape[0], dtype=np.float64)
    sub = X[:, present]
    return np.asarray(sub.sum(axis=1)).ravel().astype(np.float64)

def calc_tmm_norm_factors(counts_df):
    """Exact Robinson & Oshlack (2010) TMM normalization factors (genes x samples)."""
    mat = counts_df.values.astype(np.float64)
    lib_sizes = mat.sum(axis=0)
    # Reference sample: 75th percentile closest to mean 75th percentile
    f75 = np.array([np.quantile(mat[:, j] / lib_sizes[j], 0.75) for j in range(mat.shape[1])])
    ref_idx = int(np.argmin(np.abs(f75 - np.mean(f75))))
    ref = mat[:, ref_idx]
    n_ref = lib_sizes[ref_idx]

    factors = np.ones(mat.shape[1], dtype=np.float64)
    for j in range(mat.shape[1]):
        if j == ref_idx:
            continue
        obs = mat[:, j]
        n_obs = lib_sizes[j]
        mask = (obs > 0) & (ref > 0)
        if mask.sum() < 50:
            continue
        obs_m, ref_m = obs[mask], ref[mask]
        logR = np.log2((obs_m / n_obs) / (ref_m / n_ref))
        absE = 0.5 * (np.log2(obs_m / n_obs) + np.log2(ref_m / n_ref))
        v = (n_obs - obs_m) / (n_obs * obs_m) + (n_ref - ref_m) / (n_ref * ref_m)
        # Trim 30% M, 5% A
        n = len(logR)
        lo_m, hi_m = int(np.floor(n * 0.30)), int(np.ceil(n * 0.70))
        lo_a, hi_a = int(np.floor(n * 0.05)), int(np.ceil(n * 0.95))
        keep_m = np.zeros(n, dtype=bool)
        keep_m[np.argsort(logR)[lo_m:hi_m]] = True
        keep_a = np.zeros(n, dtype=bool)
        keep_a[np.argsort(absE)[lo_a:hi_a]] = True
        keep = keep_m & keep_a & np.isfinite(logR) & np.isfinite(v) & (v > 0)
        if keep.sum() > 10:
            w = 1.0 / v[keep]
            factors[j] = 2.0 ** (np.sum(w * logR[keep]) / np.sum(w))
    factors = factors / np.exp(np.mean(np.log(factors)))
    return pd.Series(factors, index=counts_df.columns), counts_df.columns[ref_idx]

def hl_ci(diffs):
    diffs = np.asarray(diffs, dtype=np.float64)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    if n == 0:
        return np.nan, np.nan, np.nan, np.nan
    walsh = [(diffs[i] + diffs[j]) / 2.0 for i in range(n) for j in range(i, n)]
    hl = float(np.median(walsh))
    rng = np.random.default_rng(42)
    boots = [np.median(rng.choice(diffs, size=n, replace=True)) for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    try:
        p = stats.wilcoxon(diffs).pvalue if np.any(diffs != 0) else 1.0
    except Exception:
        p = np.nan
    return hl, float(lo), float(hi), float(p)

def load_cohorts():
    cohorts = {}

    # 1. GSE212966
    ad1 = sc.read_h5ad("data_raw/human/gse212966_verified_clean.h5ad")
    X1 = ad1.raw.X if ad1.raw is not None else ad1.X
    v1 = np.array(ad1.raw.var_names if ad1.raw is not None else ad1.var_names)
    if not sp.issparse(X1):
        X1 = sp.csr_matrix(X1)
    else:
        X1 = X1.tocsr()
    # Keep ADJ donors with >=100 verified acinar
    donor_col = "sample" if "sample" in ad1.obs.columns else ("patient" if "patient" in ad1.obs.columns else ad1.obs.columns[0])
    # Map clean compartments
    obs1 = ad1.obs.copy()
    obs1["donor"] = obs1[donor_col].astype(str)
    obs1["cohort"] = "GSE212966"
    if "Clean_Lineage" in obs1.columns:
        lin_map = {
            "Acinar": "Acinar_Raw", "Ductal_Epi": "Ductal_Epi",
            "Stellate_CAF": "Fibroblast_CAF", "Endothelial": "Endothelial",
            "Macrophage_Myeloid": "Myeloid", "Lymphoid": "Lymphoid"
        }
        obs1["comp"] = obs1["Clean_Lineage"].astype(str).map(lin_map).fillna("Other")
    else:
        obs1["comp"] = "Other"
    if "Condition" in obs1.columns:
        adj_mask = (obs1["Condition"] == "ADJ").values
        X1, obs1 = X1[adj_mask], obs1.iloc[adj_mask].copy()
    cohorts["GSE212966"] = (X1, v1, obs1)

    # 2. GSE229413 (SoupX)
    g22_dir = "data_raw/human/GSE229413_donors"
    meta2 = pd.read_csv(os.path.join(g22_dir, "metadata.txt"), sep=r"\s+", quotechar='"')
    mtx_file = glob.glob(os.path.join(g22_dir, "*soupX*mtx.gz"))[0]
    X2 = scipy.io.mmread(mtx_file).T.tocsr()
    feats = pd.read_csv(os.path.join(g22_dir, "features.tsv.gz"), sep="\t", header=None)
    v2 = feats[1].astype(str).values if feats.shape[1] > 1 else feats[0].astype(str).values
    # Deduplicate gene names by keeping first
    _, uniq_idx = np.unique(v2, return_index=True)
    uniq_idx = np.sort(uniq_idx)
    X2 = X2[:, uniq_idx]
    v2 = v2[uniq_idx]
    obs2 = meta2.copy()
    obs2["donor"] = obs2["patient_id"].astype(str)
    obs2["cohort"] = "GSE229413"
    ct_map = {
        "Acinar": "Acinar_Raw", "Epithelial": "Ductal_Epi",
        "Fibroblast": "Fibroblast_CAF", "Pericytes": "Fibroblast_CAF",
        "Endothelial": "Endothelial",
        "Macrophage": "Myeloid", "Granulocyte": "Myeloid", "Mast": "Myeloid",
        "B-Cells": "Lymphoid", "CD8": "Lymphoid", "CD4": "Lymphoid", "NK": "Lymphoid", "Plasma": "Lymphoid"
    }
    obs2["comp"] = obs2["cell_types"].astype(str).map(ct_map).fillna("Other")
    cohorts["GSE229413"] = (X2, v2, obs2)
    return cohorts

print("Loading GSE212966 and GSE229413...")
cohorts = load_cohorts()

# Common genes across both cohorts
common_genes = np.intersect1d(cohorts["GSE212966"][1], cohorts["GSE229413"][1])
zym_present = [g for g in ZYMOGENS if g in common_genes]
non_zym_mask = ~np.isin(common_genes, zym_present)
print(f"Common genes: {len(common_genes)} | Zymogen genes excluded in NonZym test: {len(zym_present)}")

pb_counts = {}
pb_meta = []
sc_acinar_dfs = {}

for cname, (X, v, obs) in cohorts.items():
    # Align to common_genes
    g_map = {g: i for i, g in enumerate(v)}
    idx = [g_map[g] for g in common_genes]
    Xc = X[:, idx].tocsr()
    tot_umi = np.asarray(Xc.sum(axis=1)).ravel().astype(np.float64)
    zym_umi = sum_genes(Xc, common_genes, zym_present)
    nonzym_umi = np.maximum(tot_umi - zym_umi, 1.0)
    zym_frac = zym_umi / np.maximum(tot_umi, 1.0)

    mt_genes = [g for g in common_genes if g.startswith("MT-")]
    mt_umi = sum_genes(Xc, common_genes, mt_genes)
    mt_pct = 100.0 * mt_umi / np.maximum(tot_umi, 1.0)

    ac_core = sum_genes(Xc, common_genes, ACINAR_CORE)
    excl = sum_genes(Xc, common_genes, EXCLUSION)

    # Verified immune/stroma-free acinar gate (exact Step 10 gate)
    ver_ac = (ac_core >= 10) & (excl == 0) & (tot_umi >= 500) & (mt_pct < 20.0)

    # Compute ADM score using non-zymogen CP10K AND raw CP10K for comparison
    adm_raw = np.zeros(Xc.shape[0])
    adm_nz = np.zeros(Xc.shape[0])
    for g in ADM_MARKERS:
        gv = get_gene_vec(Xc, common_genes, g)
        adm_raw += np.log1p(gv / np.maximum(tot_umi, 1.0) * 1e4)
        adm_nz += np.log1p(gv / nonzym_umi * 1e4)
    adm_raw /= len(ADM_MARKERS)
    adm_nz /= len(ADM_MARKERS)

    prolif_nz = np.mean([np.log1p(get_gene_vec(Xc, common_genes, g) / nonzym_umi * 1e4) for g in PROLIF_GENES if g in common_genes], axis=0)
    upr_nz = np.mean([np.log1p(get_gene_vec(Xc, common_genes, g) / nonzym_umi * 1e4) for g in UPR_GENES if g in common_genes], axis=0)

    # Split verified acinar within each donor into Mature (bottom 50%) vs ADM (top 50%)
    # and also extreme deciles D0-D1 (bottom 20%) vs D8-D9 (top 20%)
    donors = obs["donor"].values
    comp_final = obs["comp"].values.copy()
    comp_final[comp_final == "Acinar_Raw"] = "Acinar_Unverified"

    ac_rows = []
    for d in np.unique(donors):
        d_ac = np.where((donors == d) & ver_ac)[0]
        if len(d_ac) < 100:
            continue
        # Within-donor cubic UMI-residualized ADM score (Step 10)
        x_u = np.log1p(tot_umi[d_ac])
        y_a = adm_raw[d_ac]
        coef = np.polyfit(x_u, y_a, 3)
        adm_resid = y_a - np.polyval(coef, x_u)

        med = np.median(adm_resid)
        mat_idx = d_ac[adm_resid <= med]
        adm_idx = d_ac[adm_resid > med]
        comp_final[mat_idx] = "Mature_Acinar"
        comp_final[adm_idx] = "ADM_Acinar"

        q20, q80 = np.quantile(adm_resid, [0.20, 0.80])
        # Store single-cell table for verified acinar
        ano6_raw = get_gene_vec(Xc[d_ac], common_genes, "ANO6")
        egr1_raw = get_gene_vec(Xc[d_ac], common_genes, "EGR1")
        sox9_raw = get_gene_vec(Xc[d_ac], common_genes, "SOX9")
        gapdh_raw = get_gene_vec(Xc[d_ac], common_genes, "GAPDH")
        actb_raw = get_gene_vec(Xc[d_ac], common_genes, "ACTB")
        df_d = pd.DataFrame({
            "cohort": cname, "donor": f"{cname}_{d}",
            "tot_umi": tot_umi[d_ac], "nonzym_umi": nonzym_umi[d_ac],
            "zym_frac": zym_frac[d_ac], "mt_pct": mt_pct[d_ac],
            "adm_raw": adm_raw[d_ac], "adm_nz": adm_nz[d_ac], "adm_resid": adm_resid,
            "prolif_nz": prolif_nz[d_ac], "upr_nz": upr_nz[d_ac],
            "is_high_adm": (adm_resid > med).astype(int),
            "is_d89": (adm_resid >= q80).astype(int),
            "is_d01": (adm_resid <= q20).astype(int),
            "ANO6_umi": ano6_raw, "EGR1_umi": egr1_raw, "SOX9_umi": sox9_raw,
            "GAPDH_umi": gapdh_raw, "ACTB_umi": actb_raw
        })
        ac_rows.append(df_d)

        # Build pseudobulks for all compartments for qualifying donors
        for state in ["Mature_Acinar", "ADM_Acinar", "Ductal_Epi", "Fibroblast_CAF", "Endothelial", "Myeloid", "Lymphoid"]:
            s_idx = np.where((donors == d) & (comp_final == state))[0]
            if len(s_idx) < 50:
                continue
            key = f"{cname}__{d}__{state}"
            pb_counts[key] = np.asarray(Xc[s_idx].sum(axis=0)).ravel().astype(np.float64)
            pb_meta.append({
                "key": key, "cohort": cname, "donor": f"{cname}_{d}", "state": state,
                "n_cells": len(s_idx),
                "med_tot_umi": float(np.median(tot_umi[s_idx])),
                "med_nonzym_umi": float(np.median(nonzym_umi[s_idx])),
                "mean_zym_frac": float(np.mean(zym_frac[s_idx])),
                "pb_zym_frac": float(pb_counts[key][~non_zym_mask].sum() / pb_counts[key].sum()),
                "ano6_umi_per_cell": float(pb_counts[key][np.where(common_genes == "ANO6")[0][0]] / len(s_idx)),
                "ano6_det_pct": float(100.0 * np.mean(get_gene_vec(Xc[s_idx], common_genes, "ANO6") > 0))
            })
    sc_acinar_dfs[cname] = pd.concat(ac_rows, ignore_index=True)

pb_df = pd.DataFrame(pb_counts, index=common_genes)
meta_df = pd.DataFrame(pb_meta).set_index("key")

# Compute 4 normalizations:
# 1. Raw CPM
lib_raw = pb_df.sum(axis=0)
log2_raw_cpm = np.log2(pb_df.div(lib_raw, axis=1) * 1e6 + 0.5)

# 2. Non-Zymogen CPM (exclude 26 digestive enzymes from denominator)
lib_nz = pb_df.loc[non_zym_mask].sum(axis=0)
log2_nz_cpm = np.log2(pb_df.div(lib_nz, axis=1) * 1e6 + 0.5)

# 3. All-7-Lineage TMM (Step 11)
nf_all, ref_all = calc_tmm_norm_factors(pb_df)
eff_all = lib_raw * nf_all
log2_tmm_all = np.log2(pb_df.div(eff_all, axis=1) * 1e6 + 0.5)

# 4. Epithelial-only TMM (Mature_Acinar, ADM_Acinar, Ductal_Epi only)
epi_keys = meta_df[meta_df["state"].isin(["Mature_Acinar", "ADM_Acinar", "Ductal_Epi"])].index
nf_epi, ref_epi = calc_tmm_norm_factors(pb_df[epi_keys])
eff_epi = lib_raw[epi_keys] * nf_epi
log2_tmm_epi = np.log2(pb_df[epi_keys].div(eff_epi, axis=1) * 1e6 + 0.5)

meta_df["nf_all"] = nf_all
meta_df.loc[epi_keys, "nf_epi"] = nf_epi

print("\n=================================================================")
print("TEST 1: ZYMOGEN FRACTION & TMM FACTOR AUDIT (Mature vs ADM vs Ductal)")
print("=================================================================")
print(f"All-7-Lineage TMM ref: {ref_all} | Epi-only TMM ref: {ref_epi}")
summary1 = meta_df[meta_df["state"].isin(["Mature_Acinar", "ADM_Acinar", "Ductal_Epi"])].groupby("state").agg(
    N=("n_cells", "count"),
    Med_TotUMI=("med_tot_umi", "median"),
    Med_NonZymUMI=("med_nonzym_umi", "median"),
    PB_ZymFrac=("pb_zym_frac", lambda s: round(100*np.median(s), 1)),
    TMM_All_NF=("nf_all", "median"),
    TMM_Epi_NF=("nf_epi", "median"),
    ANO6_UMI_Cell=("ano6_umi_per_cell", "median"),
    ANO6_Det_Pct=("ano6_det_pct", "median")
).loc[["Mature_Acinar", "ADM_Acinar", "Ductal_Epi"]]
print(summary1.to_string())

print("\n=================================================================")
print("TEST 2: POSITIVE CONTROLS vs NEGATIVE HOUSEKEEPING BENCHMARK (ADM - Mature, n=10 donors)")
print("=================================================================")
donors_10 = sorted(meta_df[meta_df["state"] == "Mature_Acinar"]["donor"].unique())
rows_t2 = []
for group_label, glist in [("TARGET/POS", POS_CONTROLS), ("HOUSEKEEPING", HK_CONTROLS)]:
    for g in glist:
        if g not in common_genes:
            continue
        diffs = {m: [] for m in ["Raw_CPM", "NonZym_CPM", "TMM_Epi", "TMM_All"]}
        for d in donors_10:
            km = meta_df[(meta_df["donor"] == d) & (meta_df["state"] == "Mature_Acinar")].index[0]
            ka = meta_df[(meta_df["donor"] == d) & (meta_df["state"] == "ADM_Acinar")].index[0]
            diffs["Raw_CPM"].append(log2_raw_cpm.loc[g, ka] - log2_raw_cpm.loc[g, km])
            diffs["NonZym_CPM"].append(log2_nz_cpm.loc[g, ka] - log2_nz_cpm.loc[g, km])
            diffs["TMM_Epi"].append(log2_tmm_epi.loc[g, ka] - log2_tmm_epi.loc[g, km])
            diffs["TMM_All"].append(log2_tmm_all.loc[g, ka] - log2_tmm_all.loc[g, km])
        rec = {"Group": group_label, "Gene": g}
        for m in ["Raw_CPM", "NonZym_CPM", "TMM_Epi", "TMM_All"]:
            hl, lo, hi, p = hl_ci(diffs[m])
            pos = int(np.sum(np.array(diffs[m]) > 0))
            rec[f"{m}_HL"] = round(hl, 3)
            rec[f"{m}_pos"] = f"{pos}/10"
            rec[f"{m}_P"] = f"{p:.3g}"
        rows_t2.append(rec)
df_t2 = pd.DataFrame(rows_t2)
print(df_t2[["Group", "Gene", "Raw_CPM_HL", "Raw_CPM_pos", "NonZym_CPM_HL", "NonZym_CPM_pos", "TMM_Epi_HL", "TMM_Epi_pos", "TMM_Epi_P", "TMM_All_HL"]].to_string(index=False))

print("\n=================================================================")
print("TEST 3: EXTREME DECILES (Top 20% D8-D9 vs Bottom 20% D0-D1) — RAW vs NON-ZYM vs UMI/CELL")
print("=================================================================")
sc_all = pd.concat(sc_acinar_dfs.values(), ignore_index=True)
ext_rows = []
for d, gdf in sc_all.groupby("donor"):
    lo_df = gdf[gdf["is_d01"] == 1]
    hi_df = gdf[gdf["is_d89"] == 1]
    ext_rows.append({
        "donor": d,
        "ZymFrac_D01": 100.0 * lo_df["zym_frac"].mean(),
        "ZymFrac_D89": 100.0 * hi_df["zym_frac"].mean(),
        "ANO6_RawCPM_FC": (hi_df["ANO6_umi"].sum()/hi_df["tot_umi"].sum()) / max(lo_df["ANO6_umi"].sum()/lo_df["tot_umi"].sum(), 1e-12),
        "ANO6_NonZymCPM_FC": (hi_df["ANO6_umi"].sum()/hi_df["nonzym_umi"].sum()) / max(lo_df["ANO6_umi"].sum()/lo_df["nonzym_umi"].sum(), 1e-12),
        "ANO6_UMI_Cell_FC": hi_df["ANO6_umi"].mean() / max(lo_df["ANO6_umi"].mean(), 1e-12),
        "GAPDH_RawCPM_FC": (hi_df["GAPDH_umi"].sum()/hi_df["tot_umi"].sum()) / max(lo_df["GAPDH_umi"].sum()/lo_df["tot_umi"].sum(), 1e-12),
        "GAPDH_NonZymCPM_FC": (hi_df["GAPDH_umi"].sum()/hi_df["nonzym_umi"].sum()) / max(lo_df["GAPDH_umi"].sum()/lo_df["nonzym_umi"].sum(), 1e-12),
        "ANO6_over_GAPDH_FC": (hi_df["ANO6_umi"].sum()/max(hi_df["GAPDH_umi"].sum(),1)) / max(lo_df["ANO6_umi"].sum()/max(lo_df["GAPDH_umi"].sum(),1), 1e-12),
    })
df_ext = pd.DataFrame(ext_rows)
print(df_ext.round(3).to_string(index=False))
for col in ["ANO6_RawCPM_FC", "ANO6_NonZymCPM_FC", "ANO6_UMI_Cell_FC", "GAPDH_RawCPM_FC", "GAPDH_NonZymCPM_FC", "ANO6_over_GAPDH_FC"]:
    lfc = np.log2(df_ext[col].values)
    hl, lo, hi, p = hl_ci(lfc)
    print(f"  {col:20s}: median FC={np.median(df_ext[col]):.2f}x | HL log2={hl:+.3f} [{lo:+.3f}, {hi:+.3f}] | pos={int(np.sum(lfc>0))}/10 | Wilcoxon P={p:.4g}")

print("\n=================================================================")
print("TEST 4: ZYMOGEN-ADJUSTED SINGLE-CELL HC3 CIRCUIT (NonZym CP10K + ZymFrac + Prolif + UPR)")
print("=================================================================")
for cname, df_c in sc_acinar_dfs.items():
    df_c = df_c.copy()
    df_c["ano6_nz"] = np.log1p(df_c["ANO6_umi"] / df_c["nonzym_umi"] * 1e4)
    df_c["egr1_nz"] = np.log1p(df_c["EGR1_umi"] / df_c["nonzym_umi"] * 1e4)
    df_c["sox9_nz"] = np.log1p(df_c["SOX9_umi"] / df_c["nonzym_umi"] * 1e4)
    df_c["log_nz_umi"] = np.log1p(df_c["nonzym_umi"])
    dummies = pd.get_dummies(df_c["donor"], drop_first=True, dtype=float)

    # 1. ADM_nz -> ANO6_nz (adjusted for NonZym_UMI, ZymFrac, MT%, Prolif, UPR, Donor)
    X_adm = pd.concat([df_c[["adm_nz", "log_nz_umi", "zym_frac", "mt_pct", "prolif_nz", "upr_nz"]], dummies], axis=1)
    X_adm = sm.add_constant(X_adm)
    m_adm = sm.OLS(df_c["ano6_nz"], X_adm).fit(cov_type="HC3")

    # 2. ANO6_nz -> EGR1_nz (adjusted for NonZym_UMI, ZymFrac, MT%, Prolif, UPR, Donor)
    X_e = pd.concat([df_c[["ano6_nz", "log_nz_umi", "zym_frac", "mt_pct", "prolif_nz", "upr_nz"]], dummies], axis=1)
    X_e = sm.add_constant(X_e)
    m_egr1 = sm.OLS(df_c["egr1_nz"], X_e).fit(cov_type="HC3")
    m_sox9 = sm.OLS(df_c["sox9_nz"], X_e).fit(cov_type="HC3")

    print(f"  {cname} (n={len(df_c)} cells):")
    print(f"    ADM_nz  -> ANO6_nz (Zym+Prolif+UPR adj): beta={m_adm.params['adm_nz']:+.4f}, P={m_adm.pvalues['adm_nz']:.3e} | ZymFrac beta={m_adm.params['zym_frac']:+.4f}")
    print(f"    ANO6_nz -> EGR1_nz (Zym+Prolif+UPR adj): beta={m_egr1.params['ano6_nz']:+.4f}, P={m_egr1.pvalues['ano6_nz']:.3e}")
    print(f"    ANO6_nz -> SOX9_nz (Zym+Prolif+UPR adj): beta={m_sox9.params['ano6_nz']:+.4f}, P={m_sox9.pvalues['ano6_nz']:.3e}")

print("\n=================================================================")
print("TEST 5: FIXED WITHIN-DONOR DELTA-vs-DELTA CORRELATIONS (ADM - Mature, n=10 donors, Epi TMM)")
print("=================================================================")
delta_mat = pd.DataFrame(index=donors_10, columns=POS_CONTROLS, dtype=float)
for d in donors_10:
    km = meta_df[(meta_df["donor"] == d) & (meta_df["state"] == "Mature_Acinar")].index[0]
    ka = meta_df[(meta_df["donor"] == d) & (meta_df["state"] == "ADM_Acinar")].index[0]
    for g in POS_CONTROLS:
        delta_mat.loc[d, g] = log2_tmm_epi.loc[g, ka] - log2_tmm_epi.loc[g, km]
rows_t5 = []
for g in POS_CONTROLS[1:]:
    r, p = stats.spearmanr(delta_mat["ANO6"], delta_mat[g])
    rows_t5.append({"Delta_Gene_vs_Delta_ANO6": g, "N_Donors": 10, "Spearman_rho": round(r, 3), "P_raw": p})
df_t5 = pd.DataFrame(rows_t5)
df_t5["FDR_BH"] = multipletests(df_t5["P_raw"], method="fdr_bh")[1]
print(df_t5.to_string(index=False))

df_t2.to_csv(os.path.join(OUT_DIR, "step11b_hk_vs_pos_normalization_audit.csv"), index=False)
df_ext.to_csv(os.path.join(OUT_DIR, "step11b_extreme_decile_zymogen_audit.csv"), index=False)
print("\nSaved audit tables to human_arm/results/pdik1l_grade_pb/")
