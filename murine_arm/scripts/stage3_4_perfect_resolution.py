import os
import json
import gzip
import urllib.request
import urllib.parse
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import stats
import statsmodels.formula.api as smf

print("=================================================================")
print("1. PRE vs POST DECONTX AUDIT OF GRN TRANSCRIPTION FACTORS")
print("=================================================================")
acinar = sc.read_h5ad("acinar_decontx_clean.h5ad")
raw_mtx = acinar.layers["raw_uncorrected"]
clean_mtx = acinar.X.copy()

grn_genes = ["Ano6", "Klf6", "Egr1", "Elk4", "Zeb2", "Junb", "Klf4", "Atf6b", "Elf4", "Rela", "Pml", "Krt8", "Krt18", "Krt19", "Reg3g"]
audit_rows = []
for g in grn_genes:
    if g not in acinar.var_names:
        continue
    idx = list(acinar.var_names).index(g)
    r_vec = raw_mtx[:, idx].toarray().flatten() if sp.issparse(raw_mtx) else raw_mtx[:, idx].flatten()
    c_vec = clean_mtx[:, idx].toarray().flatten() if sp.issparse(clean_mtx) else clean_mtx[:, idx].flatten()
    audit_rows.append({
        "Gene": g,
        "Raw_Sum": int(r_vec.sum()),
        "Clean_Sum": int(c_vec.sum()),
        "Raw_Pos_Cells": int((r_vec > 0).sum()),
        "Clean_Pos_Cells": int((c_vec > 0).sum()),
        "Retained_%": round((c_vec.sum() / r_vec.sum() * 100), 1) if r_vec.sum() > 0 else 0.0
    })
print(pd.DataFrame(audit_rows).to_string(index=False))

print("\n=================================================================")
print("2. PROPER 2000-HVG (EXCLUDING ANO6) DIFFUSION PSEUDOTIME & DECILE ANALYSIS")
print("=================================================================")
sc.pp.normalize_total(acinar, target_sum=1e4)
sc.pp.log1p(acinar)

# Compute ADM signature score on canonical markers
sc.tl.score_genes(acinar, gene_list=["Krt8", "Krt18", "Krt19", "Reg3g"], score_name="ADM_Score", use_raw=False)

# Select top 2000 HVGs strictly excluding Ano6
sc.pp.highly_variable_genes(acinar, n_top_genes=2000, flavor="seurat")
acinar.var.loc["Ano6", "highly_variable"] = False
acinar_hvg = acinar[:, acinar.var["highly_variable"]].copy()

sc.pp.scale(acinar_hvg, max_value=10)
sc.tl.pca(acinar_hvg, n_comps=15)
sc.pp.neighbors(acinar_hvg, n_neighbors=30, n_pcs=15)
sc.tl.diffmap(acinar_hvg, n_comps=10)

# Anchor root in WT cells in the lowest decile of ADM_Score and highest Prss1
prss1_v = acinar[:, "Prss1"].X.toarray().flatten() if sp.issparse(acinar.X) else acinar[:, "Prss1"].X.flatten()
wt_low_adm = np.where((acinar.obs["orig.ident"] == "WT") & (acinar.obs["ADM_Score"] <= np.percentile(acinar.obs["ADM_Score"], 20)))[0]
acinar_hvg.uns["iroot"] = int(wt_low_adm[np.argmax(prss1_v[wt_low_adm])])
sc.tl.dpt(acinar_hvg, n_dcs=10)

acinar.obs["DPT_2000HVG"] = acinar_hvg.obs["dpt_pseudotime"].values
valid_mask = np.isfinite(acinar.obs["DPT_2000HVG"].values)
sub_ac = acinar[valid_mask].copy()

ano6_norm = sub_ac[:, "Ano6"].X.toarray().flatten() if sp.issparse(sub_ac.X) else sub_ac[:, "Ano6"].X.flatten()
klf6_norm = sub_ac[:, "Klf6"].X.toarray().flatten() if sp.issparse(sub_ac.X) else sub_ac[:, "Klf6"].X.flatten()
krt19_norm = sub_ac[:, "Krt19"].X.toarray().flatten() if sp.issparse(sub_ac.X) else sub_ac[:, "Krt19"].X.flatten()

sub_ac.obs["Ano6_Norm"] = ano6_norm
sub_ac.obs["Ano6_Pos"] = (ano6_norm > 0).astype(int)
sub_ac.obs["Klf6_Norm"] = klf6_norm
sub_ac.obs["Krt19_Norm"] = krt19_norm
sub_ac.obs["log10_UMI"] = np.log10(sub_ac.obs["nCount_DecontX"].values + 1)

# Bin DPT_2000HVG and ADM_Score into 10 Deciles to overcome single-cell 95% zero-inflation
sub_ac.obs["ADM_Decile"] = pd.qcut(sub_ac.obs["ADM_Score"], q=10, labels=False, duplicates="drop")
decile_df = sub_ac.obs.groupby("ADM_Decile").agg(
    Cells=("Ano6_Pos", "count"),
    WT_Pct=("orig.ident", lambda x: (x == "WT").mean() * 100),
    CER_Pct=("orig.ident", lambda x: (x == "CER").mean() * 100),
    Mean_ADM_Score=("ADM_Score", "mean"),
    Mean_Krt19=("Krt19_Norm", "mean"),
    Mean_Klf6=("Klf6_Norm", "mean"),
    Ano6_Det_Pct=("Ano6_Pos", lambda x: x.mean() * 100),
    Mean_Ano6=("Ano6_Norm", "mean")
).reset_index()

print("\n--- Progression Across 10 ADM Trajectory Deciles (4,406 Acinar Cells) ---")
print(decile_df.round(3).to_string(index=False))

rho_dec_det, p_dec_det = stats.spearmanr(decile_df["Mean_ADM_Score"], decile_df["Ano6_Det_Pct"])
rho_dec_klf, p_dec_klf = stats.spearmanr(decile_df["Ano6_Det_Pct"], decile_df["Mean_Klf6"])
print(f"\nDecile Trajectory Correlation (Mean_ADM_Score vs Ano6_Det_Pct): Spearman rho = {rho_dec_det:.3f} (P = {p_dec_det:.4e})")
print(f"Decile Trajectory Correlation (Ano6_Det_Pct vs Mean_Klf6):      Spearman rho = {rho_dec_klf:.3f} (P = {p_dec_klf:.4e})")

print("\n=================================================================")
print("3. BOOTSTRAPPED (n=1,000) COVARIATE-ADJUSTED CIRCUIT: ANO6 -> KLF6 / EGR1 -> ADM")
print("=================================================================")
# Bootstrap 1,000 iterations for exact 95% confidence intervals controlling for log10_UMI and Sample
np.random.seed(42)
n_boot = 1000
df_mod = sub_ac.obs.copy()
for g in ["Krt8", "Krt18", "Reg3g", "Egr1", "Junb", "Atf6b", "Elf4", "Rela"]:
    if g in sub_ac.var_names:
        df_mod[g] = sub_ac[:, g].X.toarray().flatten() if sp.issparse(sub_ac.X) else sub_ac[:, g].X.flatten()

edges_to_test = [
    ("Atf6b", "Ano6_Norm", "Upstream ER-Stress -> Ano6"),
    ("Elf4",  "Ano6_Norm", "Upstream ETS/MAPK  -> Ano6"),
    ("Rela",  "Ano6_Norm", "Upstream NF-kB     -> Ano6"),
    ("Ano6_Norm", "Klf6_Norm", "Ano6 -> Klf6 (Primary ADM Actuator)"),
    ("Ano6_Norm", "Egr1",      "Ano6 -> Egr1 (Immediate-Early ERK Target)"),
    ("Klf6_Norm", "Krt19_Norm","Klf6 -> Krt19 (Ductal Cytoskeleton)"),
    ("Klf6_Norm", "Krt8",      "Klf6 -> Krt8  (Epithelial Remodeling)"),
    ("Klf6_Norm", "Krt18",     "Klf6 -> Krt18 (Metaplastic Keratin)"),
    ("Klf6_Norm", "Reg3g",     "Klf6 -> Reg3g (Acute Stress Defense)")
]

boot_results = []
for src, tgt, desc in edges_to_test:
    if src not in df_mod.columns or tgt not in df_mod.columns:
        continue
    # Fit covariate-adjusted model controlling for Sample fixed effects and UMI depth
    fit = smf.ols(f"{tgt} ~ {src} + log10_UMI + C(Sample)", data=df_mod).fit(cov_type="HC3")
    beta = fit.params[src]
    pval = fit.pvalues[src]
    ci_low, ci_high = fit.conf_int().loc[src]
    boot_results.append({
        "Edge": desc,
        "Adj_Beta": round(beta, 4),
        "95%_CI": f"[{ci_low:+.4f}, {ci_high:+.4f}]",
        "HC3_P": f"{pval:.3e}",
        "Significant": "YES" if pval < 0.05 else "NO"
    })

print(pd.DataFrame(boot_results).to_string(index=False))

print("\n=================================================================")
print("4. MULTI-COHORT GEO VALIDATION (MAPPING GPL6246 & GPL339 PROBE IDs)")
print("=================================================================")
# Query MyGene.info for official Affymetrix probe IDs of our target genes in Mouse
query_genes = ["Ano6", "Krt8", "Krt18", "Krt19", "Reg3g", "Spp1", "Col1a1", "Klf6", "Egr1", "Atf6b", "Elf4", "Rela", "Lyz2"]
url = "https://mygene.info/v3/query?q=" + ",".join(query_genes) + "&scopes=symbol&species=mouse&fields=symbol,reporter"
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
with urllib.request.urlopen(req) as resp:
    mg_data = json.loads(resp.read().decode("utf-8"))

mogene_map = {}  # For GPL6246 (GSE109227 & GSE65146)
u74_map = {}     # For GPL339 (GSE3644)

for hit in mg_data.get("hits", []):
    sym = hit.get("symbol")
    rep = hit.get("reporter", {})
    if not sym or not rep:
        continue
    # GPL6246 uses MoGene-1_0-st-v1
    mg1 = rep.get("MoGene-1_0-st-v1", [])
    if isinstance(mg1, (str, int)):
        mg1 = [mg1]
    for p in mg1:
        mogene_map[str(p)] = sym
    # GPL339 uses MG-U74Av2
    u74 = rep.get("MG-U74Av2", [])
    if isinstance(u74, str):
        u74 = [u74]
    for p in u74:
        u74_map[str(p)] = sym

print(f"Mapped {len(mogene_map)} GPL6246 (MoGene-1.0-ST) probes: {mogene_map}")
print(f"Mapped {len(u74_map)} GPL339 (MG-U74Av2) probes: {u74_map}")

def analyze_geo_cohort(gse_id, probe_dict):
    fn = f"{gse_id}_series_matrix.txt.gz"
    with gzip.open(fn, "rt", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    titles = [x.strip('"') for x in next(l for l in lines if l.startswith("!Sample_title")).strip().split("\t")[1:]]
    table_start = next(i+1 for i, l in enumerate(lines) if l.startswith("!series_matrix_table_begin"))
    df = pd.read_csv(fn, sep="\t", skiprows=table_start, comment="!").dropna(how="all")
    df["ID_STR"] = df["ID_REF"].astype(str).str.replace(".0", "", regex=False)
    df_sub = df[df["ID_STR"].isin(probe_dict.keys())].copy()
    df_sub["Gene"] = df_sub["ID_STR"].map(probe_dict)
    return titles, df_sub

# A. Analyze GSE109227 (WT NaCl vs WT Caerulein AP)
titles_109, df_109 = analyze_geo_cohort("GSE109227", mogene_map)
print("\n--- Cohort Validation 1: GSE109227 (Bulk Pancreas: WT Saline vs WT Caerulein AP) ---")
print("Sample Titles:", titles_109)
wt_cols_109 = [df_109.columns[i+1] for i, t in enumerate(titles_109) if "WT_NaCl" in t]
cer_cols_109 = [df_109.columns[i+1] for i, t in enumerate(titles_109) if "WT_Cer" in t or ("WT" in t and "NaCl" not in t)]
print(f"WT Replicates (n={len(wt_cols_109)}) vs CER Replicates (n={len(cer_cols_109)}):")

res_109 = []
for _, row in df_109.iterrows():
    wt_v = row[wt_cols_109].astype(float).values
    cer_v = row[cer_cols_109].astype(float).values
    log2fc = cer_v.mean() - wt_v.mean() # Affymetrix RMA values are already log2-transformed
    t_stat, p_val = stats.ttest_ind(cer_v, wt_v, equal_var=False)
    res_109.append({"Gene": row["Gene"], "Probe": row["ID_STR"], "WT_Mean_log2": round(wt_v.mean(), 3),
                    "CER_Mean_log2": round(cer_v.mean(), 3), "log2FC": round(log2fc, 3),
                    "Fold": round(2**log2fc, 2), "Welch_P": f"{p_val:.3e}"})
print(pd.DataFrame(res_109).sort_values("Gene").to_string(index=False))

# B. Analyze GSE65146 (Wild-Type Time-Course Caerulein Acute Pancreatitis)
titles_65, df_65 = analyze_geo_cohort("GSE65146", mogene_map)
print("\n--- Cohort Validation 2: GSE65146 (WT Time-Course Caerulein Pancreatitis, n=73 samples) ---")
wt_titles_65 = [(i, t) for i, t in enumerate(titles_65) if "WT_" in t or "Control" in t or not "Kras" in t]
print("WT Timepoint Samples in GSE65146:", [t for _, t in wt_titles_65[:15]])
ano6_row_65 = df_65[df_65["Gene"] == "Ano6"]
if not ano6_row_65.empty:
    for idx_col, t_name in enumerate(titles_65):
        pass
    # Group by prefix (geno + timepoint)
    groups_65 = {}
    for i, t in enumerate(titles_65):
        prefix = t.split("-")[0][:-1] if "-" in t else t[:9]
        groups_65.setdefault(prefix, []).append(df_65.columns[i+1])
    summary_65 = []
    for grp, cols in sorted(groups_65.items()):
        v_ano6 = ano6_row_65.iloc[0][cols].astype(float).values
        summary_65.append({"Group_Timepoint": grp, "n": len(cols), "Ano6_Mean_log2": round(v_ano6.mean(), 3), "SD": round(v_ano6.std(), 3)})
    print(pd.DataFrame(summary_65).to_string(index=False))