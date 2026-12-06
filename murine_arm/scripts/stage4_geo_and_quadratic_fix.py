import os
import gzip
import urllib.request
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

print("=================================================================")
print("1. TESTING QUADRATIC (IMPULSE-WAVE) TRAJECTORY ACROSS ADM DECILES")
print("=================================================================")
# Using the exact 10-decile trajectory values from Stage 3/4
decile_data = pd.DataFrame({
    "Decile": np.arange(10),
    "Mean_ADM_Score": [-0.672, -0.343, 0.114, 0.596, 1.293, 1.707, 1.977, 2.207, 2.459, 3.021],
    "Mean_Krt19":     [0.002,  0.014,  0.103, 0.218, 0.663, 1.179, 1.759, 2.079, 2.252, 2.506],
    "Mean_Klf6":      [0.227,  0.297,  0.362, 0.454, 0.721, 0.869, 0.982, 0.985, 0.838, 0.441],
    "Ano6_Det_Pct":   [0.680,  0.680,  0.455, 0.454, 2.045, 5.669, 8.409, 7.483, 5.227, 1.814]
})

# Fit Linear vs Quadratic (Impulse Wave) Polynomial Models: Ano6_Det_Pct ~ Decile + Decile^2
mod_lin = smf.ols("Ano6_Det_Pct ~ Decile", data=decile_data).fit()
mod_quad = smf.ols("Ano6_Det_Pct ~ Decile + I(Decile**2)", data=decile_data).fit()
mod_klf6_lin = smf.ols("Ano6_Det_Pct ~ Mean_Klf6", data=decile_data).fit()

print(f"Linear Trajectory Model (Ano6 ~ Decile):               R2 = {mod_lin.rsquared:.3f}, P = {mod_lin.f_pvalue:.4f}")
print(f"Quadratic Impulse-Wave Model (Ano6 ~ Decile + Decile^2): R2 = {mod_quad.rsquared:.3f}, Model P = {mod_quad.f_pvalue:.4e}, Quad_Term P = {mod_quad.pvalues['I(Decile ** 2)']:.4e}")
print(f"Direct Coupling Model (Ano6_Det_Pct ~ Mean_Klf6):      R2 = {mod_klf6_lin.rsquared:.3f}, P = {mod_klf6_lin.f_pvalue:.4e}")

print("\n=================================================================")
print("2. DOWNLOADING OFFICIAL NCBI GEO PLATFORM ANNOTATIONS (GPL6246 & GPL339)")
print("=================================================================")
target_symbols = {
    "ANO6": "Ano6", "TMEM16F": "Ano6", "1810020G14RIK": "Ano6",
    "KRT8": "Krt8", "KRT18": "Krt18", "KRT19": "Krt19",
    "REG3G": "Reg3g", "SPP1": "Spp1", "COL1A1": "Col1a1",
    "KLF6": "Klf6", "EGR1": "Egr1", "RELA": "Rela",
    "ATF6B": "Atf6b", "ELF4": "Elf4", "LYZ2": "Lyz2", "LYZS": "Lyz2",
    "LGALS1": "Lgals1", "CD44": "Cd44", "MERTK": "Mertk", "AXL": "Axl"
}

def load_gpl_annotation(gpl_id, ftp_subdir):
    annot_file = f"{gpl_id}.annot.gz"
    if not os.path.exists(annot_file):
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{ftp_subdir}/{gpl_id}/annot/{annot_file}"
        print(f"Downloading official NCBI annotation: {url} ...")
        urllib.request.urlretrieve(url, annot_file)
    
    probe_to_gene = {}
    with gzip.open(annot_file, "rt", encoding="utf-8", errors="ignore") as f:
        header = None
        sym_idx = None
        for line in f:
            if line.startswith("#") or line.startswith("^") or line.startswith("!"):
                continue
            parts = line.rstrip("\n").split("\t")
            if header is None:
                header = [p.strip() for p in parts]
                for i, col_name in enumerate(header):
                    if "symbol" in col_name.lower():
                        sym_idx = i
                        break
                continue
            if sym_idx is not None and len(parts) > sym_idx:
                probe_id = parts[0].strip()
                raw_syms = parts[sym_idx].upper().replace("///", "//").split("//")
                for s in raw_syms:
                    s_clean = s.strip()
                    if s_clean in target_symbols:
                        probe_to_gene[probe_id] = target_symbols[s_clean]
                        break
    return probe_to_gene

gpl6246_map = load_gpl_annotation("GPL6246", "GPL6nnn")
gpl339_map = load_gpl_annotation("GPL339", "GPLnnn")
print(f"Mapped {len(gpl6246_map)} probes on GPL6246 (MoGene-1.0-ST): {gpl6246_map}")
print(f"Mapped {len(gpl339_map)} probes on GPL339 (MG-U74Av2):      {gpl339_map}")

def parse_series_matrix(gse_id, probe_map):
    fn = f"{gse_id}_series_matrix.txt.gz"
    with gzip.open(fn, "rt", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()
    titles = [x.strip('"') for x in next(l for l in lines if l.startswith("!Sample_title")).strip().split("\t")[1:]]
    table_start = next(i+1 for i, l in enumerate(lines) if l.startswith("!series_matrix_table_begin"))
    df = pd.read_csv(fn, sep="\t", skiprows=table_start, comment="!").dropna(how="all")
    df["ID_STR"] = df["ID_REF"].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    df_sub = df[df["ID_STR"].isin(probe_map.keys())].copy()
    df_sub["Gene"] = df_sub["ID_STR"].map(probe_map)
    return titles, df_sub

print("\n=================================================================")
print("3. EXTERNAL COHORT 1: GSE109227 (WT Saline n=5 vs WT Caerulein AP n=6)")
print("=================================================================")
titles_109, df_109 = parse_series_matrix("GSE109227", gpl6246_map)
wt_cols_109 = [df_109.columns[i+1] for i, t in enumerate(titles_109) if "WT_NaCl" in t]
cer_cols_109 = [df_109.columns[i+1] for i, t in enumerate(titles_109) if "WT_Caer" in t]

res_109 = []
for _, row in df_109.iterrows():
    wt_v = row[wt_cols_109].astype(float).values
    cer_v = row[cer_cols_109].astype(float).values
    log2fc = cer_v.mean() - wt_v.mean()
    t_stat, p_val = stats.ttest_ind(cer_v, wt_v, equal_var=False)
    res_109.append({
        "Gene": row["Gene"], "Probe": row["ID_STR"],
        "WT_Mean": round(wt_v.mean(), 3), "CER_Mean": round(cer_v.mean(), 3),
        "log2FC": round(log2fc, 3), "Fold": round(2**log2fc, 2),
        "t_stat": round(t_stat, 2), "Welch_P": p_val
    })
df_res_109 = pd.DataFrame(res_109).sort_values("Welch_P")
# Benjamini-Hochberg FDR across tested panel
from statsmodels.stats.multitest import multipletests
df_res_109["BH_FDR"] = multipletests(df_res_109["Welch_P"], method="fdr_bh")[1]
df_res_109["Welch_P"] = df_res_109["Welch_P"].apply(lambda x: f"{x:.3e}")
df_res_109["BH_FDR"] = df_res_109["BH_FDR"].apply(lambda x: f"{x:.3e}")
print(df_res_109.to_string(index=False))

print("\n=================================================================")
print("4. EXTERNAL COHORT 2: GSE65146 (WT Acute Pancreatitis Time-Course: 0h to 168h)")
print("=================================================================")
titles_65, df_65 = parse_series_matrix("GSE65146", gpl6246_map)
# Identify WT samples and extract timepoint
wt_65_meta = []
for i, t in enumerate(titles_65):
    if t.startswith("WT_"):
        tp = t.split("_")[1].split("-")[0][:-1] # e.g., 00h, 03h, 12h, 24h, 36h, 48h, 60h, 72h, 84h, 96h, 168h
        wt_65_meta.append((tp, df_65.columns[i+1]))

tp_df = pd.DataFrame(wt_65_meta, columns=["Timepoint", "Col"])
key_65_genes = ["Ano6", "Klf6", "Egr1", "Rela", "Krt19", "Krt8", "Spp1", "Col1a1", "Lyz2"]
tp_summary = []
for tp, grp in tp_df.groupby("Timepoint"):
    cols = grp["Col"].tolist()
    row_dict = {"Timepoint": tp, "n": len(cols)}
    for g in key_65_genes:
        g_rows = df_65[df_65["Gene"] == g]
        if not g_rows.empty:
            vals = g_rows.iloc[0][cols].astype(float).values
            row_dict[g] = round(vals.mean(), 3)
    tp_summary.append(row_dict)
df_tp_sum = pd.DataFrame(tp_summary)
print(df_tp_sum.to_string(index=False))

# Test WT Peak Acute Phase (24h-48h) vs Baseline (00h) in GSE65146
cols_0h = tp_df[tp_df["Timepoint"] == "00h"]["Col"].tolist()
cols_peak = tp_df[tp_df["Timepoint"].isin(["24h", "36h", "48h"])]["Col"].tolist()
print(f"\n--- GSE65146 Acute Remodeling Window (24h-48h, n={len(cols_peak)}) vs Baseline (00h, n={len(cols_0h)}) ---")
res_65 = []
for g in key_65_genes:
    g_rows = df_65[df_65["Gene"] == g]
    if not g_rows.empty:
        v0 = g_rows.iloc[0][cols_0h].astype(float).values
        vp = g_rows.iloc[0][cols_peak].astype(float).values
        lfc = vp.mean() - v0.mean()
        t_s, p_v = stats.ttest_ind(vp, v0, equal_var=False)
        res_65.append({"Gene": g, "0h_Mean": round(v0.mean(), 3), "24_48h_Mean": round(vp.mean(), 3),
                       "log2FC": round(lfc, 3), "Fold": round(2**lfc, 2), "Welch_P": f"{p_v:.3e}"})
print(pd.DataFrame(res_65).to_string(index=False))

print("\n=================================================================")
print("5. EXTERNAL COHORT 3: GSE3644 (WT Saline vs WT Caerulein AP)")
print("=================================================================")
titles_36, df_36 = parse_series_matrix("GSE3644", gpl339_map)
print("GSE3644 Sample Titles:", titles_36)
wt_sal_36 = [df_36.columns[i+1] for i, t in enumerate(titles_36) if "saline" in t.lower() and "wild" in t.lower()]
wt_cer_36 = [df_36.columns[i+1] for i, t in enumerate(titles_36) if "caerulein" in t.lower() and "wild" in t.lower()]
res_36 = []
for _, row in df_36.iterrows():
    v_s = np.log2(row[wt_sal_36].astype(float).values + 1)
    v_c = np.log2(row[wt_cer_36].astype(float).values + 1)
    lfc = v_c.mean() - v_s.mean()
    t_s, p_v = stats.ttest_ind(v_c, v_s, equal_var=False)
    res_36.append({"Gene": row["Gene"], "Probe": row["ID_STR"], "Saline_log2": round(v_s.mean(), 3),
                   "CER_log2": round(v_c.mean(), 3), "log2FC": round(lfc, 3), "Welch_P": f"{p_v:.3e}"})
print(pd.DataFrame(res_36).sort_values("Gene").to_string(index=False))