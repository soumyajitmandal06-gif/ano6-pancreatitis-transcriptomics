import os
import gzip
import urllib.request
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

print("=================================================================")
print("1. STAGE 3 FIX: NON-CIRCULAR ADM PSEUDOTIME & NORMALIZED CORRELATION")
print("=================================================================")
acinar = sc.read_h5ad("acinar_decontx_clean.h5ad")

# Store raw DecontX integer counts in a layer, then normalize to CP10K + log1p
acinar.layers["decontx_counts"] = acinar.X.copy()
sc.pp.normalize_total(acinar, target_sum=1e4)
sc.pp.log1p(acinar)

# Build ADM trajectory STRICTLY EXCLUDING Ano6 to prevent mathematical circularity!
adm_panel = [g for g in ["Prss1", "Cpa1", "Cela1", "Krt8", "Krt18", "Krt19", "Reg3g", "Sox9", "Clu", "Spp1"] if g in acinar.var_names]
print(f"ADM Trajectory Feature Panel (Ano6 Excluded!): {adm_panel}")

acinar_adm = acinar[:, adm_panel].copy()
sc.pp.pca(acinar_adm, n_comps=min(5, len(adm_panel)-1))
sc.pp.neighbors(acinar_adm, n_neighbors=15, use_rep="X_pca")
sc.tl.diffmap(acinar_adm)

# Anchor root cell in WT acinar cells with highest normalized Prss1 and zero Krt19
prss1_vec = acinar_adm[:, "Prss1"].X.toarray().flatten() if sp.issparse(acinar_adm.X) else acinar_adm[:, "Prss1"].X.flatten()
krt19_vec = acinar_adm[:, "Krt19"].X.toarray().flatten() if sp.issparse(acinar_adm.X) else acinar_adm[:, "Krt19"].X.flatten()
wt_candidates = np.where((acinar.obs["orig.ident"] == "WT") & (krt19_vec == 0))[0]
root_idx = wt_candidates[np.argmax(prss1_vec[wt_candidates])]
acinar_adm.uns["iroot"] = int(root_idx)
sc.tl.dpt(acinar_adm)

acinar.obs["DPT_NoAno6"] = acinar_adm.obs["dpt_pseudotime"].values

# Also compute an independent ADM Module Score (Krt8 + Krt18 + Krt19 + Reg3g) excluding Ano6
sc.tl.score_genes(acinar, gene_list=["Krt8", "Krt18", "Krt19", "Reg3g"], score_name="ADM_Score", use_raw=False)

# Extract log-normalized expression of key genes
genes_of_interest = ["Ano6", "Krt8", "Krt18", "Krt19", "Reg3g", "Elk4", "Klf6", "Zeb2", "Egr1", "Junb", "Rela", "Atf6b", "Elf4", "Pml"]
present_goi = [g for g in genes_of_interest if g in acinar.var_names]

df_ac = pd.DataFrame(index=acinar.obs_names)
for g in present_goi:
    vec = acinar[:, g].X.toarray().flatten() if sp.issparse(acinar.X) else acinar[:, g].X.flatten()
    df_ac[g] = vec

df_ac["DPT_NoAno6"] = acinar.obs["DPT_NoAno6"].values
df_ac["ADM_Score"] = acinar.obs["ADM_Score"].values
df_ac["log10_UMI"] = np.log10(acinar.obs["nCount_DecontX"].values + 1)
df_ac["Condition"] = acinar.obs["orig.ident"].values
df_ac["Sample"] = acinar.obs["Sample"].values

# Drop any infinite/NaN pseudotime cells if present
df_ac = df_ac.replace([np.inf, -np.inf], np.nan).dropna(subset=["DPT_NoAno6", "ADM_Score"])

r_pear_dpt, p_pear_dpt = stats.pearsonr(df_ac["DPT_NoAno6"], df_ac["Ano6"])
r_spear_dpt, p_spear_dpt = stats.spearmanr(df_ac["DPT_NoAno6"], df_ac["Ano6"])
r_pear_adm, p_pear_adm = stats.pearsonr(df_ac["ADM_Score"], df_ac["Ano6"])
r_spear_adm, p_spear_adm = stats.spearmanr(df_ac["ADM_Score"], df_ac["Ano6"])

print(f"Non-Circular Ano6 vs DPT_NoAno6 -> Pearson r = {r_pear_dpt:.3f} (P={p_pear_dpt:.2e}) | Spearman rho = {r_spear_dpt:.3f} (P={p_spear_dpt:.2e})")
print(f"Non-Circular Ano6 vs ADM_Score  -> Pearson r = {r_pear_adm:.3f} (P={p_pear_adm:.2e}) | Spearman rho = {r_spear_adm:.3f} (P={p_spear_adm:.2e})")

# Within-CER only correlation (eliminating WT vs CER group shift)
df_cer = df_ac[df_ac["Condition"] == "CER"]
r_cer_adm, p_cer_adm = stats.spearmanr(df_cer["ADM_Score"], df_cer["Ano6"])
print(f"Within-CER Acinar Only (n={len(df_cer)} cells) Ano6 vs ADM_Score -> Spearman rho = {r_cer_adm:.3f} (P={p_cer_adm:.2e})")

print("\n=================================================================")
print("2. STAGE 4A: AUDITING LOCAL GRN FILES (adjacencies.tsv & motifs.csv)")
print("=================================================================")
if os.path.exists("adjacencies.tsv"):
    df_adj = pd.read_csv("adjacencies.tsv", sep="\t")
    print("Top 15 GRNBoost2 regulators of Ano6 in adjacencies.tsv:")
    ano6_adj = df_adj[df_adj["target"] == "Ano6"].sort_values(by="importance", ascending=False).head(15)
    print(ano6_adj.to_string(index=False))

if os.path.exists("motifs.csv"):
    df_mot = pd.read_csv("motifs.csv")
    print(f"\nmotifs.csv shape: {df_mot.shape}")
    # Search for rows containing Ano6 in target genes
    ano6_mask = df_mot.apply(lambda col: col.astype(str).str.contains("Ano6", case=False, na=False)).any(axis=1)
    df_mot_ano6 = df_mot[ano6_mask]
    print(f"Motif rows targeting Ano6: {len(df_mot_ano6)}")
    if len(df_mot_ano6) > 0:
        print(df_mot_ano6.iloc[:, :8].head(20).to_string())

print("\n=================================================================")
print("3. STAGE 4B: NORMALIZED, SAMPLE-FIXED-EFFECT PARTIAL REGRESSION")
print("=================================================================")
print("Model 1 (All Acinar, controlling for DPT, UMI depth & Mouse Sample Fixed Effects):")
print("Formula: Target ~ Ano6 + ADM_Score + DPT_NoAno6 + log10_UMI + C(Sample)")

downstream_candidates = [g for g in ["Elk4", "Klf6", "Zeb2", "Egr1", "Krt19", "Reg3g"] if g in df_ac.columns]
for tgt in downstream_candidates:
    # OLS with Sample fixed effects and HC3 heteroskedasticity-consistent standard errors
    mod_all = smf.ols(f"{tgt} ~ Ano6 + ADM_Score + DPT_NoAno6 + log10_UMI + C(Sample)", data=df_ac).fit(cov_type="HC3")
    mod_cer = smf.ols(f"{tgt} ~ Ano6 + ADM_Score + DPT_NoAno6 + log10_UMI + C(Sample)", data=df_cer).fit(cov_type="HC3")
    print(f"Target: {tgt:6s} | All-Acinar Beta: {mod_all.params['Ano6']:+7.4f} (P={mod_all.pvalues['Ano6']:.3e}) | Within-CER Beta: {mod_cer.params['Ano6']:+7.4f} (P={mod_cer.pvalues['Ano6']:.3e})")

print("\n--- Testing Direct & Indirect Mediation Paths (With vs Without Confounder Control) ---")
for med in ["Elk4", "Klf6", "Zeb2"]:
    if med not in df_ac.columns:
        continue
    # Naive univariate (flawed Section 15 method) vs Covariate-Adjusted (Sample + log10_UMI + DPT_NoAno6)
    m_naive_a = smf.ols(f"{med} ~ Ano6", data=df_ac).fit()
    m_naive_b = smf.ols(f"Krt19 ~ {med} + Ano6", data=df_ac).fit()
    naive_ind = m_naive_a.params["Ano6"] * m_naive_b.params[med]
    
    m_adj_a = smf.ols(f"{med} ~ Ano6 + DPT_NoAno6 + log10_UMI + C(Sample)", data=df_ac).fit(cov_type="HC3")
    m_adj_b = smf.ols(f"Krt19 ~ {med} + Ano6 + DPT_NoAno6 + log10_UMI + C(Sample)", data=df_ac).fit(cov_type="HC3")
    adj_ind = m_adj_a.params["Ano6"] * m_adj_b.params[med]
    
    print(f"Mediator {med:5s} -> Krt19 | Naive Unadjusted Indirect: {naive_ind:+7.4f} | Covariate-Adjusted Indirect: {adj_ind:+7.4f} (PathA P={m_adj_a.pvalues['Ano6']:.2e}, PathB P={m_adj_b.pvalues[med]:.2e})")

print("\n=================================================================")
print("4. INSPECTING DOWNLOADED GEO SERIES MATRICES (GSE109227, GSE65146, GSE3644)")
print("=================================================================")
for gse in ["GSE109227", "GSE65146", "GSE3644"]:
    fn = f"{gse}_series_matrix.txt.gz"
    if not os.path.exists(fn):
        continue
    with gzip.open(fn, "rt", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    supp_files = [l.strip() for l in lines if l.startswith("!Series_supplementary_file") or l.startswith("!Sample_supplementary_file") or l.startswith("!Series_platform_id")]
    table_start = next((i+1 for i, l in enumerate(lines) if l.startswith("!series_matrix_table_begin")), None)
    df_mat = pd.read_csv(fn, sep="\t", skiprows=table_start, comment="!") if table_start else pd.DataFrame()
    print(f"\n{gse}: Table shape = {df_mat.shape}")
    for sf in supp_files[:3]:
        print(f"  Info: {sf[:100]}")
    if not df_mat.empty:
        print(f"  First 5 ID_REF values: {df_mat.iloc[:5, 0].tolist()}")