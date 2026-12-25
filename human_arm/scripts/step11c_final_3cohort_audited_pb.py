import os, glob, tarfile, tempfile, warnings
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
OUT_DIR = "human_arm/results/final_audited"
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
KEY_GENES = ["ANO6", "EGR1", "SOX9", "KRT19", "KRT8", "SPP1", "CAMK2D", "PRKCA", "MAPK1", "MAPK3"]
HK_GENES = ["GAPDH", "ACTB", "RPL13A", "RPLP0", "PPIA", "UBC", "EEF1A1", "TPT1"]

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
    return np.asarray(X[:, present].sum(axis=1)).ravel().astype(np.float64)

def calc_tmm_norm_factors(counts_df):
    mat = counts_df.values.astype(np.float64)
    lib_sizes = mat.sum(axis=0)
    f75 = np.array([np.quantile(mat[:, j] / lib_sizes[j], 0.75) for j in range(mat.shape[1])])
    ref_idx = int(np.argmin(np.abs(f75 - np.mean(f75))))
    ref, n_ref = mat[:, ref_idx], lib_sizes[ref_idx]
    factors = np.ones(mat.shape[1], dtype=np.float64)
    for j in range(mat.shape[1]):
        if j == ref_idx:
            continue
        obs, n_obs = mat[:, j], lib_sizes[j]
        mask = (obs > 0) & (ref > 0)
        if mask.sum() < 50:
            continue
        obs_m, ref_m = obs[mask], ref[mask]
        logR = np.log2((obs_m / n_obs) / (ref_m / n_ref))
        absE = 0.5 * (np.log2(obs_m / n_obs) + np.log2(ref_m / n_ref))
        v = (n_obs - obs_m) / (n_obs * obs_m) + (n_ref - ref_m) / (n_ref * ref_m)
        n = len(logR)
        keep_m = np.zeros(n, dtype=bool); keep_m[np.argsort(logR)[int(np.floor(n*0.30)):int(np.ceil(n*0.70))]] = True
        keep_a = np.zeros(n, dtype=bool); keep_a[np.argsort(absE)[int(np.floor(n*0.05)):int(np.ceil(n*0.95))]] = True
        keep = keep_m & keep_a & np.isfinite(logR) & np.isfinite(v) & (v > 0)
        if keep.sum() > 10:
            w = 1.0 / v[keep]
            factors[j] = 2.0 ** (np.sum(w * logR[keep]) / np.sum(w))
    factors = factors / np.exp(np.mean(np.log(factors)))
    return pd.Series(factors, index=counts_df.columns)

def hl_ci(diffs):
    diffs = np.asarray(diffs, dtype=np.float64)
    diffs = diffs[np.isfinite(diffs)]
    n = len(diffs)
    walsh = [(diffs[i] + diffs[j]) / 2.0 for i in range(n) for j in range(i, n)]
    hl = float(np.median(walsh))
    rng = np.random.default_rng(42)
    boots = [np.median(rng.choice(diffs, size=n, replace=True)) for _ in range(2000)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    p = float(stats.wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
    return hl, float(lo), float(hi), p

def dl_meta(betas, ses):
    betas, ses = np.asarray(betas, float), np.asarray(ses, float)
    w = 1.0 / (ses ** 2)
    mu_fe = np.sum(w * betas) / np.sum(w)
    Q = np.sum(w * (betas - mu_fe) ** 2)
    df = len(betas) - 1
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_re = 1.0 / (ses ** 2 + tau2)
    mu_re = np.sum(w_re * betas) / np.sum(w_re)
    se_re = np.sqrt(1.0 / np.sum(w_re))
    z = mu_re / se_re
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    I2 = max(0.0, (Q - df) / Q) * 100.0 if Q > 0 else 0.0
    return mu_re, se_re, z, p, I2

def load_gse155698_acinar():
    """Load the 4 qualifying GSE155698 tissue donors (>=100 verified acinar)."""
    tar_files = sorted(glob.glob("data_raw/human/GSE155698/*TISSUE*.tar.gz")) + sorted(glob.glob("data_raw/human/GSE155698/*AdjNorm*.tar.gz"))
    # Deduplicate by basename
    seen, unique_tars = set(), []
    for tf in sorted(glob.glob("data_raw/human/GSE155698/*.tar.gz")):
        bn = os.path.basename(tf)
        if "PBMC" in bn.upper() or bn in seen:
            continue
        seen.add(bn)
        unique_tars.append(tf)

    X_list, obs_list = [], []
    ref_genes = None
    for tf in unique_tars:
        sname = os.path.basename(tf).replace(".tar.gz", "")
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(tf, "r:gz") as tar:
                tar.extractall(tmp)
            # Find filtered_feature_bc_matrix or matrix.mtx.gz
            mtx_paths = glob.glob(os.path.join(tmp, "**", "*matrix.mtx*"), recursive=True)
            filt = [p for p in mtx_paths if "filtered" in p.lower()]
            mpath = filt[0] if filt else (mtx_paths[0] if mtx_paths else None)
            if mpath is None:
                continue
            mdir = os.path.dirname(mpath)
            ad = sc.read_10x_mtx(mdir, var_names="gene_symbols", cache=False)
            ad.var_names_make_unique()
            X = ad.X.tocsr() if sp.issparse(ad.X) else sp.csr_matrix(ad.X)
            v = np.array(ad.var_names)
            tot = np.asarray(X.sum(axis=1)).ravel().astype(float)
            mt_g = [g for g in v if g.startswith("MT-")]
            mt = 100.0 * sum_genes(X, v, mt_g) / np.maximum(tot, 1.0)
            ac_core = sum_genes(X, v, ACINAR_CORE)
            excl = sum_genes(X, v, EXCLUSION)
            ver = (ac_core >= 10) & (excl == 0) & (tot >= 500) & (mt < 20.0)
            if ver.sum() >= 100:
                if ref_genes is None:
                    ref_genes = v
                # Align to ref_genes
                gmap = {g: i for i, g in enumerate(v)}
                common_idx = [gmap[g] for g in ref_genes if g in gmap]
                if len(common_idx) == len(ref_genes):
                    X_list.append(X[ver][:, common_idx])
                    obs_list.append(pd.DataFrame({"donor": sname, "cohort": "GSE155698"}, index=range(int(ver.sum()))))
    if not X_list:
        return None, None, None
    return sp.vstack(X_list).tocsr(), ref_genes, pd.concat(obs_list, ignore_index=True)

print("1. Loading all 3 harmonized human cohorts (strict lineage + immune/stroma-free gate)...")

# --- GSE212966 ---
ad1 = sc.read_h5ad("data_raw/human/gse212966_verified_clean.h5ad")
X1 = ad1.raw.X if ad1.raw is not None else ad1.X
v1 = np.array(ad1.raw.var_names if ad1.raw is not None else ad1.var_names)
X1 = X1.tocsr() if sp.issparse(X1) else sp.csr_matrix(X1)
obs1 = ad1.obs.copy()
donor_col = next((c for c in ["Sample", "sample", "Donor", "donor", "GSM", "patient"] if c in obs1.columns), obs1.columns[0])
obs1["donor"] = obs1[donor_col].astype(str)
if "Condition" in obs1.columns:
    m_adj = (obs1["Condition"].astype(str) == "ADJ").values
    X1, obs1 = X1[m_adj], obs1.iloc[m_adj].copy()
is_ac1 = (obs1["Clean_Lineage"].astype(str) == "Acinar").values
tot1 = np.asarray(X1.sum(axis=1)).ravel().astype(float)
mt1 = 100.0 * sum_genes(X1, v1, [g for g in v1 if g.startswith("MT-")]) / np.maximum(tot1, 1.0)
ver1 = is_ac1 & (sum_genes(X1, v1, ACINAR_CORE) >= 10) & (sum_genes(X1, v1, EXCLUSION) == 0) & (tot1 >= 500) & (mt1 < 20.0)
# Keep donors >=100
d1_counts = pd.Series(obs1["donor"].values[ver1]).value_counts()
keep_d1 = set(d1_counts[d1_counts >= 100].index)
ver1 = ver1 & obs1["donor"].isin(keep_d1).values
X1_ac, obs1_ac = X1[ver1], obs1.iloc[ver1][["donor"]].assign(cohort="GSE212966").reset_index(drop=True)

# --- GSE229413 ---
g22_dir = "data_raw/human/GSE229413_donors"
meta2 = pd.read_csv(os.path.join(g22_dir, "metadata.txt"), sep=r"\s+", quotechar='"')
X2 = scipy.io.mmread(glob.glob(os.path.join(g22_dir, "*soupX*mtx.gz"))[0]).T.tocsr()
feats2 = pd.read_csv(os.path.join(g22_dir, "features.tsv.gz"), sep="\t", header=None)
v2 = feats2[1].astype(str).values if feats2.shape[1] > 1 else feats2[0].astype(str).values
_, uidx = np.unique(v2, return_index=True); uidx = np.sort(uidx)
X2, v2 = X2[:, uidx], v2[uidx]
meta2["donor"] = meta2["patient_id"].astype(str)
is_ac2 = (meta2["cell_types"].astype(str) == "Acinar").values
tot2 = np.asarray(X2.sum(axis=1)).ravel().astype(float)
mt2 = 100.0 * sum_genes(X2, v2, [g for g in v2 if g.startswith("MT-")]) / np.maximum(tot2, 1.0)
ver2 = is_ac2 & (sum_genes(X2, v2, ACINAR_CORE) >= 10) & (sum_genes(X2, v2, EXCLUSION) == 0) & (tot2 >= 500) & (mt2 < 20.0)
d2_counts = pd.Series(meta2["donor"].values[ver2]).value_counts()
keep_d2 = set(d2_counts[d2_counts >= 100].index)
ver2 = ver2 & meta2["donor"].isin(keep_d2).values
X2_ac, obs2_ac = X2[ver2], meta2.iloc[ver2][["donor"]].assign(cohort="GSE229413").reset_index(drop=True)

# --- GSE155698 ---
X3_ac, v3, obs3_ac = load_gse155698_acinar()

print(f"  Verified strict acinar cells: GSE212966={X1_ac.shape[0]} ({obs1_ac['donor'].nunique()} donors) | "
      f"GSE229413={X2_ac.shape[0]} ({obs2_ac['donor'].nunique()} donors) | "
      f"GSE155698={X3_ac.shape[0]} ({obs3_ac['donor'].nunique()} donors)")

# Common genes across all 3 cohorts
common_genes = np.intersect1d(np.intersect1d(v1, v2), v3)
zym_present = [g for g in ZYMOGENS if g in common_genes]
non_zym_mask = ~np.isin(common_genes, zym_present)

cohort_data = [
    ("GSE212966", X1_ac, v1, obs1_ac),
    ("GSE229413", X2_ac, v2, obs2_ac),
    ("GSE155698", X3_ac, v3, obs3_ac),
]

pb_counts = {}
pb_meta = []
sc_tables = {}

for cname, X, v, obs in cohort_data:
    gmap = {g: i for i, g in enumerate(v)}
    Xc = X[:, [gmap[g] for g in common_genes]].tocsr()
    tot = np.asarray(Xc.sum(axis=1)).ravel().astype(float)
    zym = sum_genes(Xc, common_genes, zym_present)
    nz = np.maximum(tot - zym, 1.0)
    zfrac = zym / np.maximum(tot, 1.0)
    mt = 100.0 * sum_genes(Xc, common_genes, [g for g in common_genes if g.startswith("MT-")]) / np.maximum(tot, 1.0)

    adm_raw = np.mean([np.log1p(get_gene_vec(Xc, common_genes, g) / np.maximum(tot, 1.0) * 1e4) for g in ADM_MARKERS], axis=0)
    adm_nz = np.mean([np.log1p(get_gene_vec(Xc, common_genes, g) / nz * 1e4) for g in ADM_MARKERS], axis=0)
    prolif_nz = np.mean([np.log1p(get_gene_vec(Xc, common_genes, g) / nz * 1e4) for g in PROLIF_GENES if g in common_genes], axis=0)
    upr_nz = np.mean([np.log1p(get_gene_vec(Xc, common_genes, g) / nz * 1e4) for g in UPR_GENES if g in common_genes], axis=0)

    rows = []
    for d in sorted(obs["donor"].unique()):
        idx = np.where(obs["donor"].values == d)[0]
        x_u = np.log1p(tot[idx])
        coef = np.polyfit(x_u, adm_raw[idx], 3)
        adm_resid = adm_raw[idx] - np.polyval(coef, x_u)
        med = np.median(adm_resid)
        q20, q80 = np.quantile(adm_resid, [0.20, 0.80])

        for label, sub_mask in [("Mature_Acinar", adm_resid <= med), ("ADM_Acinar", adm_resid > med),
                                ("D01_Mature", adm_resid <= q20), ("D89_HighADM", adm_resid >= q80)]:
            s_idx = idx[sub_mask]
            key = f"{cname}__{d}__{label}"
            pb_counts[key] = np.asarray(Xc[s_idx].sum(axis=0)).ravel().astype(float)
            pb_meta.append({
                "key": key, "cohort": cname, "donor": f"{cname}_{d}", "state": label,
                "n_cells": len(s_idx), "pb_zym_frac": float(pb_counts[key][~non_zym_mask].sum() / pb_counts[key].sum()),
                "ano6_umi_cell": float(pb_counts[key][np.where(common_genes == "ANO6")[0][0]] / len(s_idx))
            })

        df_d = pd.DataFrame({
            "cohort": cname, "donor": f"{cname}_{d}",
            "tot_umi": tot[idx], "nonzym_umi": nz[idx], "zym_frac": zfrac[idx], "mt_pct": mt[idx],
            "adm_nz": adm_nz[idx], "prolif_nz": prolif_nz[idx], "upr_nz": upr_nz[idx],
        })
        for g in KEY_GENES:
            df_d[f"{g}_nz"] = np.log1p(get_gene_vec(Xc[idx], common_genes, g) / nz[idx] * 1e4)
        rows.append(df_d)
    sc_tables[cname] = pd.concat(rows, ignore_index=True)

pb_df = pd.DataFrame(pb_counts, index=common_genes)
meta_df = pd.DataFrame(pb_meta).set_index("key")

# 50/50 split TMM (within acinar Mature vs ADM across all 14 donors)
split_keys = meta_df[meta_df["state"].isin(["Mature_Acinar", "ADM_Acinar"])].index
lib_raw = pb_df[split_keys].sum(axis=0)
lib_nz = pb_df.loc[non_zym_mask, split_keys].sum(axis=0)
nf_ac = calc_tmm_norm_factors(pb_df[split_keys])
log2_raw = np.log2(pb_df[split_keys].div(lib_raw, axis=1) * 1e6 + 0.5)
log2_nz = np.log2(pb_df[split_keys].div(lib_nz, axis=1) * 1e6 + 0.5)
log2_tmm = np.log2(pb_df[split_keys].div(lib_raw * nf_ac, axis=1) * 1e6 + 0.5)

# Extreme deciles D89 vs D01 (all 14 donors)
ext_keys = meta_df[meta_df["state"].isin(["D01_Mature", "D89_HighADM"])].index
lib_raw_e = pb_df[ext_keys].sum(axis=0)
lib_nz_e = pb_df.loc[non_zym_mask, ext_keys].sum(axis=0)
nf_e = calc_tmm_norm_factors(pb_df[ext_keys])
log2_raw_e = np.log2(pb_df[ext_keys].div(lib_raw_e, axis=1) * 1e6 + 0.5)
log2_nz_e = np.log2(pb_df[ext_keys].div(lib_nz_e, axis=1) * 1e6 + 0.5)
log2_tmm_e = np.log2(pb_df[ext_keys].div(lib_raw_e * nf_e, axis=1) * 1e6 + 0.5)

donors_14 = sorted(meta_df[meta_df["state"] == "Mature_Acinar"]["donor"].unique())

print("\n=================================================================")
print(f"1. LOCKED 3-COHORT (14-DONOR) D8-D9 vs D0-D1 AUDIT (RAW UMI/CELL vs NON-ZYM CPM vs TMM)")
print("=================================================================")
rows_14 = []
for grp, gl in [("TARGET/ADM/KINASE", KEY_GENES), ("HOUSEKEEPING", HK_GENES)]:
    for g in gl:
        d_raw, d_nz, d_tmm, d_umi = [], [], [], []
        gidx = np.where(common_genes == g)[0][0]
        for d in donors_14:
            k0 = meta_df[(meta_df["donor"] == d) & (meta_df["state"] == "D01_Mature")].index[0]
            k9 = meta_df[(meta_df["donor"] == d) & (meta_df["state"] == "D89_HighADM")].index[0]
            d_raw.append(log2_raw_e.loc[g, k9] - log2_raw_e.loc[g, k0])
            d_nz.append(log2_nz_e.loc[g, k9] - log2_nz_e.loc[g, k0])
            d_tmm.append(log2_tmm_e.loc[g, k9] - log2_tmm_e.loc[g, k0])
            u0 = pb_df.iloc[gidx][k0] / meta_df.loc[k0, "n_cells"]
            u9 = pb_df.iloc[gidx][k9] / meta_df.loc[k9, "n_cells"]
            d_umi.append(np.log2((u9 + 1e-4) / (u0 + 1e-4)))
        hl_u, lo_u, hi_u, p_u = hl_ci(d_umi)
        hl_n, lo_n, hi_n, p_n = hl_ci(d_nz)
        hl_t, lo_t, hi_t, p_t = hl_ci(d_tmm)
        rows_14.append({
            "Group": grp, "Gene": g,
            "UMI_Cell_HL": round(hl_u, 3), "UMI_pos": f"{int(np.sum(np.array(d_umi)>0))}/14", "UMI_P": p_u,
            "NonZym_HL": round(hl_n, 3), "NonZym_pos": f"{int(np.sum(np.array(d_nz)>0))}/14", "NonZym_P": p_n,
            "TMM_HL": round(hl_t, 3), "TMM_pos": f"{int(np.sum(np.array(d_tmm)>0))}/14", "TMM_P": p_t,
            "RawCPM_HL": round(hl_ci(d_raw)[0], 3)
        })
df_14 = pd.DataFrame(rows_14)
print(df_14[["Group", "Gene", "UMI_Cell_HL", "UMI_pos", "NonZym_HL", "NonZym_pos", "NonZym_P", "TMM_HL", "TMM_pos", "TMM_P"]].to_string(index=False))

print("\n=================================================================")
print("2. LOCKED 3-COHORT (20,037-CELL) ZYMOGEN + PROLIF + UPR ADJUSTED HC3 META-ANALYSIS")
print("=================================================================")
edges = [
    ("ADM_nz -> ANO6_nz", "adm_nz", "ANO6_nz"),
    ("ANO6_nz -> EGR1_nz", "ANO6_nz", "EGR1_nz"),
    ("ANO6_nz -> SOX9_nz", "ANO6_nz", "SOX9_nz"),
    ("ANO6_nz -> KRT19_nz", "ANO6_nz", "KRT19_nz"),
    ("ANO6_nz -> KRT8_nz", "ANO6_nz", "KRT8_nz"),
    ("ANO6_nz -> SPP1_nz", "ANO6_nz", "SPP1_nz"),
    ("PRKCA_nz -> ANO6_nz", "PRKCA_nz", "ANO6_nz"),
    ("CAMK2D_nz -> ANO6_nz", "CAMK2D_nz", "ANO6_nz"),
    ("MAPK1_nz -> ANO6_nz", "MAPK1_nz", "ANO6_nz"),
    ("MAPK3_nz -> ANO6_nz", "MAPK3_nz", "ANO6_nz"),
]
meta_rows = []
for ename, xcol, ycol in edges:
    betas, ses, c_b = [], [], {}
    for cname in ["GSE212966", "GSE229413", "GSE155698"]:
        dfc = sc_tables[cname].copy()
        dfc["log_nz_umi"] = np.log1p(dfc["nonzym_umi"])
        dums = pd.get_dummies(dfc["donor"], drop_first=True, dtype=float)
        Xmat = sm.add_constant(pd.concat([dfc[[xcol, "log_nz_umi", "zym_frac", "mt_pct", "prolif_nz", "upr_nz"]], dums], axis=1))
        fit = sm.OLS(dfc[ycol], Xmat).fit(cov_type="HC3")
        betas.append(fit.params[xcol])
        ses.append(fit.bse[xcol])
        c_b[cname] = fit.params[xcol]
    mu, se, z, p, I2 = dl_meta(betas, ses)
    meta_rows.append({
        "Edge": ename,
        "G21_B": round(c_b["GSE212966"], 4), "G22_B": round(c_b["GSE229413"], 4), "G15_B": round(c_b["GSE155698"], 4),
        "Meta_B": round(mu, 4), "Meta_SE": round(se, 4), "Z": round(z, 2), "P_raw": p, "I2_pct": round(I2, 1)
    })
df_meta = pd.DataFrame(meta_rows)
df_meta["FDR_BH"] = multipletests(df_meta["P_raw"], method="fdr_bh")[1]
print(df_meta.to_string(index=False))

df_14.to_csv(os.path.join(OUT_DIR, "human_3cohort_14donor_d89_vs_d01_audit.csv"), index=False)
df_meta.to_csv(os.path.join(OUT_DIR, "human_3cohort_20037cell_zym_prolif_upr_hc3_meta.csv"), index=False)
print("\nSaved locked 3-cohort audited tables to human_arm/results/final_audited/")
