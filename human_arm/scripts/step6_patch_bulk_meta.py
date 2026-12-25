import os, gzip, io, json, urllib.request, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

mg = json.loads(urllib.request.urlopen(
    "https://mygene.info/v3/query?q=symbol:ANO6&species=human&fields=reporter", timeout=20
).read().decode("utf-8"))
all_probes = set(["A_23_P389118", "A_33_P3286804"])
for v in mg["hits"][0].get("reporter", {}).values():
    all_probes.update([str(x) for x in v] if isinstance(v, list) else [str(v)])

def load_local_matrix(gse):
    local = f"data_raw/human/bulk/{gse}_series_matrix.txt.gz"
    meta, lines, in_t, gpl = {}, [], False, ""
    with gzip.open(local, "rt", errors="ignore") as f:
        for line in f:
            if line.startswith("!Series_platform_id"):
                gpl = line.strip().split("\t")[1].strip('"')
            elif line.startswith("!Sample_geo_accession"):
                meta["GSM"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                meta["Title"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1"):
                meta["Source"] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1"):
                k = f"Char_{len([c for c in meta if c.startswith('Char_')]) + 1}"
                meta[k] = [x.strip('"') for x in line.strip().split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                in_t = True
            elif line.startswith("!series_matrix_table_end"):
                in_t = False
            elif in_t:
                lines.append(line)
    dfe = pd.read_csv(io.StringIO("".join(lines)), sep="\t", index_col=0)
    dfe.index = dfe.index.astype(str)
    return gpl, pd.DataFrame(meta), dfe

print("=================================================================")
print("1. AUDIT PREVIOUSLY UNCLASSIFIED SAMPLES (GSE143754 & GSE71989)")
print("=================================================================")
for gse in ["GSE143754", "GSE71989", "GSE91035"]:
    gpl, dfm, _ = load_local_matrix(gse)
    print(f"\n--- {gse} (total n={len(dfm)}) unique Title/Source patterns ---")
    cols = [c for c in ["Title", "Source", "Char_1", "Char_2"] if c in dfm.columns]
    print(dfm[cols].head(10).to_string(index=False))

print("\n=================================================================")
print("2. PATCHED 5-COHORT NON-OVERLAPPING BULK META-ANALYSIS (NO GSE28735 DUPLICATE)")
print("=================================================================")
# Strict, explicit classification with zero silent drops
def strict_groups(gse, dfm):
    txt = dfm.drop(columns=["GSM"]).astype(str).agg(" ".join, axis=1).str.lower()
    out = []
    for s in txt:
        if gse == "GSE91035":
            if "chronic pancreatitis" in s: out.append("CP")
            elif "disease state: normal" in s: out.append("Normal")
            elif "disease state: benign" in s: out.append("Benign")
            elif "disease state: pdac" in s: out.append("PDAC")
            else: out.append("Unclassified")
        elif gse == "GSE143754":
            if "benign" in s: out.append("Benign")
            elif "malignant" in s: out.append("PDAC")
            elif "normal" in s: out.append("Normal")
            else: out.append("Unclassified")
        elif gse == "GSE71989":
            if "normal" in s: out.append("Normal")
            elif "pdac" in s or "tumor" in s or "cancer" in s or "pancreatic ductal" in s: out.append("PDAC")
            else: out.append("Unclassified")
        else:
            if any(k in s for k in ["adjacent", "non-tumor", "nontumor", "normal"]): out.append("Normal_Adj")
            elif any(k in s for k in ["tumor", "pdac", "cancer", "adenocarcinoma"]): out.append("PDAC")
            else: out.append("Unclassified")
    return out

rows = []
for gse in ["GSE15471", "GSE62452", "GSE71989", "GSE91035", "GSE143754"]:
    gpl, dfm, dfe = load_local_matrix(gse)
    dfm["Group"] = strict_groups(gse, dfm)
    probes = sorted(all_probes & set(dfe.index))
    sub = dfe.loc[probes].apply(pd.to_numeric, errors="coerce")
    if sub.max().max() > 50:
        sub = np.log2(sub + 1.0)
    # For GSE91035 use canonical isoform probe A_23_P389118 (NM_001025356)
    ano6 = sub.loc["A_23_P389118"] if gse == "GSE91035" and "A_23_P389118" in sub.index else sub.median(axis=0)
    dfm["ANO6"] = [ano6.get(g, np.nan) for g in dfm["GSM"]]
    counts_str = dict(dfm["Group"].value_counts())
    ctrl = dfm[dfm["Group"].isin(["Normal", "Normal_Adj", "Benign"])]["ANO6"].dropna().values
    pdac = dfm[dfm["Group"] == "PDAC"]["ANO6"].dropna().values
    t_s, p_w = stats.ttest_ind(pdac, ctrl, equal_var=False)
    sp = np.sqrt(((len(pdac)-1)*np.var(pdac, ddof=1) + (len(ctrl)-1)*np.var(ctrl, ddof=1)) / (len(pdac)+len(ctrl)-2))
    hg = (np.mean(pdac) - np.mean(ctrl)) / sp * (1 - 3 / (4*(len(pdac)+len(ctrl)) - 9))
    rows.append({
        "GSE": gse, "Total_N": len(dfm), "Counts": str(counts_str),
        "N_Ctrl": len(ctrl), "N_PDAC": len(pdac),
        "Log2FC": round(float(np.mean(pdac) - np.mean(ctrl)), 3),
        "Hedges_g": round(float(hg), 3), "Welch_P": f"{p_w:.3e}"
    })

df_clean = pd.DataFrame(rows)
print(df_clean.to_string(index=False))
df_clean.to_csv("human_arm/results/bulk_meta/human_5cohort_nonoverlapping_bulk_meta.csv", index=False)

g = df_clean["Hedges_g"].values
n1, n0 = df_clean["N_PDAC"].values, df_clean["N_Ctrl"].values
vi = (n1 + n0) / (n1 * n0) + (g ** 2) / (2 * (n1 + n0))
wi = 1.0 / vi
g_fe = np.sum(wi * g) / np.sum(wi)
Q = np.sum(wi * (g - g_fe) ** 2)
C = np.sum(wi) - np.sum(wi ** 2) / np.sum(wi)
tau2 = max(0.0, (Q - (len(g)-1)) / C)
w_re = 1.0 / (vi + tau2)
g_re = np.sum(w_re * g) / np.sum(w_re)
se_re = np.sqrt(1.0 / np.sum(w_re))
p_re = 2.0 * stats.norm.sf(abs(g_re / se_re))
I2 = max(0.0, (Q - (len(g)-1)) / Q * 100) if Q > 0 else 0.0
print(f"\nNon-Overlapping Random-Effects Meta-Analysis (k=5, N={int(n1.sum()+n0.sum())} compared, Total={int(df_clean['Total_N'].sum())}):")
print(f"  Pooled Hedges' g = {g_re:+.3f} (95% CI: [{g_re-1.96*se_re:+.3f}, {g_re+1.96*se_re:+.3f}]), P={p_re:.3e}, I^2={I2:.1f}%")
