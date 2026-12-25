import os, gzip, io, urllib.request, warnings
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse, stats

warnings.filterwarnings("ignore")
os.makedirs("human_arm/results", exist_ok=True)
os.makedirs("data_raw/human/bulk", exist_ok=True)

ad = sc.read_h5ad("data_raw/human/gse212966_annotated_raw.h5ad")
X = ad.X.tocsc() if sparse.issparse(ad.X) else sparse.csc_matrix(ad.X)
var_idx = {g: i for i, g in enumerate(ad.var_names)}

def get_gene(gene, mask=None):
    if gene not in var_idx:
        return np.zeros(ad.n_obs if mask is None else mask.sum(), dtype=np.float64)
    col = X[:, var_idx[gene]].toarray().ravel().astype(np.float64)
    return col if mask is None else col[mask]

def hc3_ols(y, X_mat):
    XtX_inv = np.linalg.pinv(X_mat.T @ X_mat)
    beta = XtX_inv @ (X_mat.T @ y)
    resid = y - X_mat @ beta
    h = np.clip(np.sum((X_mat @ XtX_inv) * X_mat, axis=1), 0, 0.9999)
    meat = (X_mat.T * ((resid / (1.0 - h)) ** 2)) @ X_mat
    cov = XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=len(y) - X_mat.shape[1])
    return beta[0], se[0], t_vals[0], p_vals[0]

print("=================================================================")
print("1. STRICT ZERO-MYELOID-SOUP SENSITIVITY TEST (GSE212966 ACINAR)")
print("=================================================================")
ac_mask = (ad.obs["Clean_Lineage"] == "Acinar").values
myeloid_sum = sum(get_gene(g, ac_mask) for g in ["C1QA", "C1QB", "TYROBP", "CD68", "PTPRC"])
pure_idx = np.where(ac_mask)[0][myeloid_sum == 0]
pure_mask = np.zeros(ad.n_obs, dtype=bool)
pure_mask[pure_idx] = True

pure_obs = ad.obs.loc[pure_mask].copy()
print(f"Pure myeloid-free Acinar cells: {len(pure_obs)} / {ac_mask.sum()} "
      f"(ADJ={(pure_obs['Condition']=='ADJ').sum()}, PDAC={(pure_obs['Condition']=='PDAC').sum()})")

duct_markers = [g for g in ["KRT8", "KRT19", "SOX9", "EPCAM", "SPP1", "MMP7", "CLU", "TFF1"] if g in var_idx]
acin_markers = [g for g in ["PRSS1", "PRSS2", "CPA1", "CPB1", "CTRB1", "CTRB2", "PNLIP", "CELA3A"] if g in var_idx]
umi = pure_obs["total_counts"].values
pure_obs["ADM_Score"] = (
    np.mean([np.log1p(get_gene(g, pure_mask) / umi * 1e4) for g in duct_markers], axis=0)
    - np.mean([np.log1p(get_gene(g, pure_mask) / umi * 1e4) for g in acin_markers], axis=0)
)
pure_obs["Decile"] = pd.qcut(pure_obs["ADM_Score"], 10, labels=False)

for g in ["ANO6", "EGR1", "KLF6", "RELA", "KRT8", "KRT19", "SOX9", "SPP1",
          "CAMK2D", "CAMK2G", "PRKACA", "PRKACB", "PRKCA", "MAPK1", "MAPK3"]:
    pure_obs[g] = get_gene(g, pure_mask)

dec_rows = []
for d in range(10):
    sub = pure_obs[pure_obs["Decile"] == d]
    tot = sub["total_counts"].sum()
    dec_rows.append({
        "Decile": d, "Cells": len(sub), "Med_UMI": round(float(sub["total_counts"].median()), 0),
        "ANO6_Det%": round(float((sub["ANO6"] > 0).mean() * 100), 2),
        "ANO6_CPM": round(float(sub["ANO6"].sum() / tot * 1e6), 2),
        "EGR1_CPM": round(float(sub["EGR1"].sum() / tot * 1e6), 2),
        "SOX9_CPM": round(float(sub["SOX9"].sum() / tot * 1e6), 2),
        "KRT19_CPM": round(float(sub["KRT19"].sum() / tot * 1e6), 2),
    })
df_pure_dec = pd.DataFrame(dec_rows)
print(df_pure_dec.to_string(index=False))
rho, p_rho = stats.spearmanr(df_pure_dec["Decile"], df_pure_dec["ANO6_CPM"])
fold = df_pure_dec["ANO6_CPM"].max() / max(df_pure_dec["ANO6_CPM"].iloc[0], 1e-6)
print(f"Pure Acinar Peak/D0 ANO6 CPM: {fold:.2f}x | Spearman rho={rho:+.3f} (P={p_rho:.4e})")
df_pure_dec.to_csv("human_arm/results/gse212966_pure_acinar_10deciles.csv", index=False)

print("\n--- Pure Acinar HC3 Circuit & Kinase Co-Expression (CaMKII/PKA vs MAPK/ERK) ---")
cov_df = pd.DataFrame({
    "intercept": 1.0,
    "log_umi": np.log1p(umi),
    "pct_mt": pure_obs["pct_counts_mt"].values,
    "is_pdac": (pure_obs["Condition"] == "PDAC").astype(float).values,
})
for d in sorted(pure_obs["Donor"].unique())[1:]:
    cov_df[f"d_{d}"] = (pure_obs["Donor"] == d).astype(float).values
C_base = cov_df.values

lg = {g: np.log1p(pure_obs[g].values / umi * 1e4)
      for g in ["ANO6", "EGR1", "KLF6", "RELA", "KRT8", "KRT19", "SOX9", "SPP1",
                "CAMK2D", "CAMK2G", "PRKACA", "PRKACB", "PRKCA", "MAPK1", "MAPK3"]}

test_edges = [
    ("ANO6", "EGR1"), ("ANO6", "KRT8"), ("ANO6", "KRT19"),
    ("ANO6", "SOX9"), ("ANO6", "SPP1"),
    ("CAMK2D", "ANO6"), ("CAMK2G", "ANO6"), ("PRKACA", "ANO6"),
    ("PRKACB", "ANO6"), ("PRKCA", "ANO6"), ("MAPK1", "ANO6"), ("MAPK3", "ANO6"),
]
erows = []
for s, t in test_edges:
    b, se, tv, pv = hc3_ols(lg[t], np.column_stack([lg[s], C_base]))
    erows.append({"Edge": f"{s} -> {t}", "Beta_HC3": round(float(b), 5),
                  "t_stat": round(float(tv), 3), "P_value": f"{pv:.3e}"})
df_pe = pd.DataFrame(erows)
print(df_pe.to_string(index=False))
df_pe.to_csv("human_arm/results/gse212966_pure_hc3_circuit_and_kinases.csv", index=False)

print("\n=================================================================")
print("2. HUMAN BULK COHORT VALIDATION (GSE91035: Normal / CP / Benign / PDAC)")
print("=================================================================")
def fetch_series_matrix(gse):
    prefix = gse[:-3] + "nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/matrix/{gse}_series_matrix.txt.gz"
    local = f"data_raw/human/bulk/{gse}_series_matrix.txt.gz"
    if not os.path.exists(local):
        urllib.request.urlretrieve(url, local)
    return local

def parse_matrix(path):
    meta = {}
    data_lines = []
    in_table = False
    with gzip.open(path, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                meta["GSM"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                meta["Title"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                vals = [x.strip('"') for x in line.strip().split("\t")[1:]]
                k = f"Char_{len([c for c in meta if c.startswith('Char_')]) + 1}"
                meta[k] = vals
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
            elif line.startswith("!series_matrix_table_end"):
                in_table = False
            elif in_table:
                data_lines.append(line)
    df_meta = pd.DataFrame(meta)
    df_expr = pd.read_csv(io.StringIO("".join(data_lines)), sep="\t", index_col=0)
    return df_meta, df_expr

try:
    m91, e91 = parse_matrix(fetch_series_matrix("GSE91035"))
    print(f"GSE91035 loaded: {e91.shape[0]} probes x {e91.shape[1]} samples")
    print("Sample probe IDs:", list(e91.index[:5]))
    # Fetch GPL22763 soft/annot or search for ANO6 directly in probe names / platform
    gpl_url = "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL22nnn/GPL22763/soft/GPL22763_family.soft.gz"
    gpl_path = "data_raw/human/bulk/GPL22763.soft.gz"
    if not os.path.exists(gpl_path):
        urllib.request.urlretrieve(gpl_url, gpl_path)
    ano6_probes = []
    with gzip.open(gpl_path, "rt", errors="ignore") as f:
        in_tbl = False
        header = None
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_tbl = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_tbl:
                if header is None:
                    header = line.strip().split("\t")
                else:
                    if "ANO6" in line or "TMEM16F" in line:
                        parts = line.strip().split("\t")
                        ano6_probes.append((parts[0], " | ".join(parts[1:5])))
    print(f"Matched ANO6/TMEM16F probes on GPL22763: {ano6_probes}")
    group_col = [c for c in m91.columns if c.startswith("Char_") and m91[c].str.contains("disease state", case=False).any()][0]
    m91["Group"] = m91[group_col].str.replace("disease state: ", "", regex=False)
    for pid, desc in ano6_probes:
        if pid in e91.index:
            vals = e91.loc[pid].astype(float)
            tmp = m91.copy()
            tmp["ANO6"] = [vals[g] for g in tmp["GSM"]]
            print(f"\nProbe {pid} ({desc[:60]}):")
            print(tmp.groupby("Group")["ANO6"].agg(["count", "mean", "median", "std"]).round(3))
            norm = tmp[tmp["Group"] == "normal"]["ANO6"]
            pdac = tmp[tmp["Group"] == "PDAC"]["ANO6"]
            ben = tmp[tmp["Group"] == "benign"]["ANO6"]
            t_p, p_p = stats.ttest_ind(pdac, norm, equal_var=False)
            t_b, p_b = stats.ttest_ind(ben, norm, equal_var=False)
            print(f"  PDAC vs Normal: diff={pdac.mean()-norm.mean():+.3f}, Welch P={p_p:.4e}")
            print(f"  Benign vs Normal: diff={ben.mean()-norm.mean():+.3f}, Welch P={p_b:.4e}")
except Exception as ex:
    print("GSE91035 error:", ex)

print("\n=================================================================")
print("3. CHECK GSE229413 HEALTHY-DONOR SUPPLEMENTARY FILES ON NCBI GEO")
print("=================================================================")
try:
    url = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE229nnn/GSE229413/suppl/"
    html = urllib.request.urlopen(url).read().decode("utf-8", errors="ignore")
    for line in html.splitlines():
        if "href=" in line and ("GSE229413" in line or ".tar" in line or ".h5" in line or ".gz" in line):
            print(" ", line.strip()[:140])
except Exception as ex:
    print("GSE229413 listing error:", ex)
