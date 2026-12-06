import os
import gzip
import urllib.request
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

print("=================================================================")
print("1. PARSING OFFICIAL NCBI GEO ANNOTATIONS AFTER !platform_table_begin")
print("=================================================================")

# Comprehensive dictionary including historical Affymetrix aliases & Entrez Gene IDs
symbol_aliases = {
    "ANO6": "Ano6", "TMEM16F": "Ano6", "2900059G15RIK": "Ano6", "F730003B03RIK": "Ano6", "AW554778": "Ano6", "1810020G14RIK": "Ano6",
    "KRT8": "Krt8", "KRT2-8": "Krt8", "ENDOA": "Krt8",
    "KRT18": "Krt18", "KRT1-18": "Krt18", "ENDOB": "Krt18",
    "KRT19": "Krt19", "KRT1-19": "Krt19",
    "REG3G": "Reg3g", "PAP3": "Reg3g",
    "SPP1": "Spp1", "OPN": "Spp1",
    "COL1A1": "Col1a1", "COL1A2": "Col1a2",
    "KLF6": "Klf6", "CPBP": "Klf6", "ZF9": "Klf6",
    "EGR1": "Egr1", "ZIF268": "Egr1", "KROX-24": "Egr1",
    "RELA": "Rela", "NFKB3": "Rela",
    "ATF6B": "Atf6b", "CREBL1": "Atf6b",
    "ELF4": "Elf4", "MEF": "Elf4",
    "LYZ2": "Lyz2", "LYZS": "Lyz2", "LYZ": "Lyz2",
    "LGALS1": "Lgals1", "CD44": "Cd44", "MERTK": "Mertk", "AXL": "Axl"
}

entrez_ids = {
    "105722": "Ano6", "16691": "Krt8", "16668": "Krt18", "16669": "Krt19",
    "19695": "Reg3g", "20750": "Spp1", "12842": "Col1a1", "23849": "Klf6",
    "13653": "Egr1", "19697": "Rela", "12915": "Atf6b", "56501": "Elf4",
    "17105": "Lyz2", "16852": "Lgals1", "12505": "Cd44", "17289": "Mertk", "26362": "Axl"
}

def load_gpl_annotation_strict(gpl_id, ftp_subdir):
    annot_file = f"{gpl_id}.annot.gz"
    if not os.path.exists(annot_file) or os.path.getsize(annot_file) < 1000:
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{ftp_subdir}/{gpl_id}/annot/{annot_file}"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, annot_file)
    
    probe_to_gene = {}
    with gzip.open(annot_file, "rt", encoding="utf-8", errors="ignore") as f:
        in_table = False
        header = None
        sym_idx = None
        entrez_idx = None
        
        for line in f:
            line_s = line.strip()
            if not line_s:
                continue
            if line_s.startswith("!platform_table_begin"):
                in_table = True
                continue
            if line_s.startswith("!platform_table_end"):
                break
            if not in_table or line_s.startswith("#") or line_s.startswith("!"):
                continue
            
            parts = [p.strip() for p in line.rstrip("\n").split("\t")]
            if header is None:
                header = parts
                print(f"{gpl_id} Table Columns: {header[:6]}")
                for i, col_name in enumerate(header):
                    cl = col_name.lower()
                    if cl == "gene symbol" or "symbol" in cl:
                        if sym_idx is None:
                            sym_idx = i
                    if cl == "gene id" or "entrez" in cl:
                        if entrez_idx is None:
                            entrez_idx = i
                continue
            
            probe_id = parts[0]
            matched_gene = None
            
            # 1. Check Gene Symbol column
            if sym_idx is not None and len(parts) > sym_idx and parts[sym_idx]:
                tokens = parts[sym_idx].upper().replace("///", "//").split("//")
                for tok in tokens:
                    t_clean = tok.strip()
                    if t_clean in symbol_aliases:
                        matched_gene = symbol_aliases[t_clean]
                        break
            
            # 2. Fallback: Check Entrez Gene ID column
            if matched_gene is None and entrez_idx is not None and len(parts) > entrez_idx and parts[entrez_idx]:
                e_tokens = parts[entrez_idx].replace("///", "//").split("//")
                for et in e_tokens:
                    e_clean = et.strip()
                    if e_clean in entrez_ids:
                        matched_gene = entrez_ids[e_clean]
                        break
                        
            if matched_gene is not None:
                probe_to_gene[probe_id] = matched_gene
                
    return probe_to_gene

gpl6246_map = load_gpl_annotation_strict("GPL6246", "GPL6nnn")
gpl339_map = load_gpl_annotation_strict("GPL339", "GPLnnn")
print(f"Successfully mapped {len(gpl6246_map)} probes on GPL6246: {gpl6246_map}")
print(f"Successfully mapped {len(gpl339_map)} probes on GPL339:  {gpl339_map}")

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
print("2. EXTERNAL COHORT 1: GSE109227 (WT Saline n=5 vs WT Caerulein AP n=6)")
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

if len(res_109) > 0:
    df_res_109 = pd.DataFrame(res_109).sort_values("Welch_P")
    df_res_109["BH_FDR"] = multipletests(df_res_109["Welch_P"], method="fdr_bh")[1]
    df_res_109["Welch_P"] = df_res_109["Welch_P"].apply(lambda x: f"{x:.3e}")
    df_res_109["BH_FDR"] = df_res_109["BH_FDR"].apply(lambda x: f"{x:.3e}")
    print(df_res_109.to_string(index=False))

print("\n=================================================================")
print("3. EXTERNAL COHORT 2: GSE65146 (WT Acute Pancreatitis Time-Course: 0h to 168h)")
print("=================================================================")
titles_65, df_65 = parse_series_matrix("GSE65146", gpl6246_map)
wt_65_meta = []
for i, t in enumerate(titles_65):
    if t.startswith("WT_"):
        tp = t.split("_")[1].split("-")[0][:-1]
        wt_65_meta.append((tp, df_65.columns[i+1]))

tp_df = pd.DataFrame(wt_65_meta, columns=["Timepoint", "Col"])
key_65_genes = ["Ano6", "Klf6", "Egr1", "Rela", "Krt19", "Krt8", "Krt18", "Reg3g", "Spp1", "Col1a1", "Lyz2"]

# Collapse multiple probes per gene by taking the mean across probes
df_65_gene = df_65.groupby("Gene")[tp_df["Col"].tolist()].mean()

tp_summary = []
for tp, grp in tp_df.groupby("Timepoint"):
    cols = grp["Col"].tolist()
    row_dict = {"Timepoint": tp, "n": len(cols)}
    for g in key_65_genes:
        if g in df_65_gene.index:
            vals = df_65_gene.loc[g, cols].astype(float).values
            row_dict[g] = round(vals.mean(), 3)
    tp_summary.append(row_dict)
print(pd.DataFrame(tp_summary).to_string(index=False))

cols_0h = tp_df[tp_df["Timepoint"] == "00h"]["Col"].tolist()
cols_peak = tp_df[tp_df["Timepoint"].isin(["24h", "36h", "48h"])]["Col"].tolist()
print(f"\n--- GSE65146 Peak Metaplastic Window (24h-48h, n={len(cols_peak)}) vs Baseline (00h, n={len(cols_0h)}) ---")
res_65 = []
for g in key_65_genes:
    if g in df_65_gene.index:
        v0 = df_65_gene.loc[g, cols_0h].astype(float).values
        vp = df_65_gene.loc[g, cols_peak].astype(float).values
        lfc = vp.mean() - v0.mean()
        t_s, p_v = stats.ttest_ind(vp, v0, equal_var=False)
        res_65.append({"Gene": g, "0h_Mean": round(v0.mean(), 3), "24_48h_Mean": round(vp.mean(), 3),
                       "log2FC": round(lfc, 3), "Fold": round(2**lfc, 2), "t_stat": round(t_s, 2), "Welch_P": p_v})
df_res_65 = pd.DataFrame(res_65).sort_values("Welch_P")
df_res_65["BH_FDR"] = multipletests(df_res_65["Welch_P"], method="fdr_bh")[1]
df_res_65["Welch_P"] = df_res_65["Welch_P"].apply(lambda x: f"{x:.3e}")
df_res_65["BH_FDR"] = df_res_65["BH_FDR"].apply(lambda x: f"{x:.3e}")
print(df_res_65.to_string(index=False))

print("\n=================================================================")
print("4. EXTERNAL COHORT 3: GSE3644 (WT Saline n=3 vs WT Caerulein AP n=3)")
print("=================================================================")
titles_36, df_36 = parse_series_matrix("GSE3644", gpl339_map)
wt_sal_36 = [df_36.columns[i+1] for i, t in enumerate(titles_36) if "saline" in t.lower() and "wild" in t.lower()]
wt_cer_36 = [df_36.columns[i+1] for i, t in enumerate(titles_36) if "caerulein" in t.lower() and "wild" in t.lower()]
res_36 = []
for _, row in df_36.iterrows():
    v_s = np.log2(row[wt_sal_36].astype(float).values + 1)
    v_c = np.log2(row[wt_cer_36].astype(float).values + 1)
    lfc = v_c.mean() - v_s.mean()
    t_s, p_v = stats.ttest_ind(v_c, v_s, equal_var=False)
    res_36.append({"Gene": row["Gene"], "Probe": row["ID_STR"], "Saline_log2": round(v_s.mean(), 3),
                   "CER_log2": round(v_c.mean(), 3), "log2FC": round(lfc, 3), "Fold": round(2**lfc, 2), "Welch_P": f"{p_v:.3e}"})
if len(res_36) > 0:
    print(pd.DataFrame(res_36).sort_values("Gene").to_string(index=False))