import os, glob, gzip, io, urllib.request, warnings
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats

warnings.filterwarnings("ignore")
os.makedirs("human_arm/results/bulk_meta", exist_ok=True)
os.makedirs("data_raw/human/bulk", exist_ok=True)

print("=================================================================")
print("1. PERMANENTLY PATCH GSE212966 LINEAGE ANNOTATIONS")
print("=================================================================")
ad = sc.read_h5ad("data_raw/human/gse212966_annotated_raw.h5ad")
ad.obs["Clean_Lineage"] = ad.obs["Clean_Lineage"].astype(str)
# Reassign misclassified immune clusters (7=Lymphoid, 11 & 19=Myeloid/Macrophage)
ad.obs.loc[ad.obs["leiden"] == "7", "Clean_Lineage"] = "Lymphoid"
ad.obs.loc[ad.obs["leiden"].isin(["11", "19"]), "Clean_Lineage"] = "Macrophage_Myeloid"
ad.obs.loc[ad.obs["Clean_Lineage"] == "Macrophage", "Clean_Lineage"] = "Macrophage_Myeloid"
print(pd.crosstab(ad.obs["Clean_Lineage"], ad.obs["Condition"]))
ad.write_h5ad("data_raw/human/gse212966_verified_clean.h5ad")
print("Saved patched file: data_raw/human/gse212966_verified_clean.h5ad")

print("\n=================================================================")
print("2. FINISH PATCH 5: EXACT 3D C-ALPHA DISTANCES (SCRD & Ca2+ SITE)")
print("=================================================================")
for pattern, sites, label in [
    ("*Q4KMQ2*.pdb", [47, 155, 156], "Human Q4KMQ2"),
    ("*Q6P9J9*.pdb", [157], "Mouse Q6P9J9"),
]:
    hits = glob.glob(f"**/{pattern}", recursive=True)
    if not hits:
        print(f"  {label}: PDB not found locally")
        continue
    pdb = hits[0]
    ca = {}
    with open(pdb) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                ca[int(line[22:26])] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    scrd = np.array([ca[r] for r in range(525, 560) if r in ca])
    ca_site = np.array([ca[r] for r in [621, 624, 670, 673, 703, 706] if r in ca])
    print(f"  {label} ({pdb}, {len(ca)} AA):")
    for s in sites:
        if s in ca:
            d_scrd = np.min(np.linalg.norm(scrd - ca[s], axis=1))
            d_ca = np.min(np.linalg.norm(ca_site - ca[s], axis=1))
            print(f"    Res {s:3d} -> min dist to SCRD(525-559): {d_scrd:.2f} A | min dist to Ca2+-site: {d_ca:.2f} A")

print("\n=================================================================")
print("3. 6-COHORT HUMAN BULK PANCREAS META-ANALYSIS (N=396 SAMPLES)")
print("=================================================================")
def fetch_gz(url, local):
    if not os.path.exists(local):
        urllib.request.urlretrieve(url, local)
    return local

def parse_series_matrix(gse):
    prefix = gse[:-3] + "nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/matrix/{gse}_series_matrix.txt.gz"
    local = fetch_gz(url, f"data_raw/human/bulk/{gse}_series_matrix.txt.gz")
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
    return gpl, pd.DataFrame(meta), pd.read_csv(io.StringIO("".join(lines)), sep="\t", index_col=0)

def get_ano6_probes(gpl):
    prefix = gpl[:-3] + "nnn" if len(gpl) > 6 else gpl[:4] + "nnn"
    if gpl == "GPL570": prefix = "GPLnnn"
    if gpl == "GPL6244": prefix = "GPL6nnn"
    if gpl == "GPL17586": prefix = "GPL17nnn"
    if gpl == "GPL22763": prefix = "GPL22nnn"
    url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gpl}/soft/{gpl}_family.soft.gz"
    local = fetch_gz(url, f"data_raw/human/bulk/{gpl}.soft.gz")
    probes = []
    with gzip.open(local, "rt", errors="ignore") as f:
        in_t, hdr = False, None
        for line in f:
            if line.startswith("!platform_table_begin"):
                in_t = True; continue
            if line.startswith("!platform_table_end"):
                break
            if in_t:
                if hdr is None:
                    hdr = line.strip().split("\t")
                else:
                    if "\tANO6\t" in line or " ANO6 " in line or "// ANO6 //" in line or "TMEM16F" in line or "NM_001025356" in line:
                        probes.append(line.strip().split("\t")[0])
    return sorted(set(probes))

def classify_bulk(df_meta):
    txt = df_meta.drop(columns=["GSM"]).astype(str).agg(" ".join, axis=1).str.lower()
    grp = []
    for s in txt:
        if any(k in s for k in ["chronic pancreatitis"]):
            grp.append("CP")
        elif any(k in s for k in ["adjacent", "non-tumor", "nontumor", "normal", "benign"]):
            grp.append("Control")
        elif any(k in s for k in ["tumor", "pdac", "malignant", "cancer", "adenocarcinoma"]):
            grp.append("PDAC")
        else:
            grp.append("Other")
    return grp

bulk_cohorts = ["GSE15471", "GSE28735", "GSE62452", "GSE71989", "GSE91035", "GSE143754"]
meta_rows = []
for gse in bulk_cohorts:
    try:
        gpl, dfm, dfe = parse_series_matrix(gse)
        probes = [p for p in get_ano6_probes(gpl) if p in dfe.index]
        dfm["Group"] = classify_bulk(dfm)
        if not probes:
            print(f"  {gse} ({gpl}): No ANO6 probes matched")
            continue
        # Collapse multiple ANO6 probes by median (and also log2 if raw linear scale > 50)
        sub_e = dfe.loc[probes].apply(pd.to_numeric, errors="coerce")
        if sub_e.max().max() > 50:
            sub_e = np.log2(sub_e + 1.0)
        ano6 = sub_e.median(axis=0)
        dfm["ANO6"] = [ano6.get(g, np.nan) for g in dfm["GSM"]]
        c_vals = dfm[dfm["Group"] == "Control"]["ANO6"].dropna().values
        p_vals = dfm[dfm["Group"] == "PDAC"]["ANO6"].dropna().values
        if len(c_vals) >= 3 and len(p_vals) >= 3:
            t_s, p_w = stats.ttest_ind(p_vals, c_vals, equal_var=False)
            sp = np.sqrt(((len(p_vals)-1)*np.var(p_vals, ddof=1) + (len(c_vals)-1)*np.var(c_vals, ddof=1)) / (len(p_vals)+len(c_vals)-2))
            hedges_g = (np.mean(p_vals) - np.mean(c_vals)) / sp * (1 - 3 / (4*(len(p_vals)+len(c_vals)) - 9))
            meta_rows.append({
                "GSE": gse, "GPL": gpl, "N_Ctrl": len(c_vals), "N_PDAC": len(p_vals),
                "Probes": len(probes),
                "Ctrl_Mean": round(float(np.mean(c_vals)), 3),
                "PDAC_Mean": round(float(np.mean(p_vals)), 3),
                "Log2FC": round(float(np.mean(p_vals) - np.mean(c_vals)), 3),
                "Hedges_g": round(float(hedges_g), 3),
                "Welch_P": f"{p_w:.3e}",
            })
    except Exception as ex:
        print(f"  {gse} error: {ex}")

df_meta_res = pd.DataFrame(meta_rows)
print(df_meta_res.to_string(index=False))
df_meta_res.to_csv("human_arm/results/bulk_meta/human_6cohort_bulk_ano6_meta.csv", index=False)

# DerSimonian-Laird random-effects meta-analysis on Hedges' g
if len(df_meta_res) >= 2:
    g = df_meta_res["Hedges_g"].values
    n1 = df_meta_res["N_PDAC"].values
    n0 = df_meta_res["N_Ctrl"].values
    vi = (n1 + n0) / (n1 * n0) + (g ** 2) / (2 * (n1 + n0))
    wi = 1.0 / vi
    g_fe = np.sum(wi * g) / np.sum(wi)
    Q = np.sum(wi * (g - g_fe) ** 2)
    df_q = len(g) - 1
    C = np.sum(wi) - np.sum(wi ** 2) / np.sum(wi)
    tau2 = max(0.0, (Q - df_q) / C)
    w_re = 1.0 / (vi + tau2)
    g_re = np.sum(w_re * g) / np.sum(w_re)
    se_re = np.sqrt(1.0 / np.sum(w_re))
    z_re = g_re / se_re
    p_re = 2.0 * stats.norm.sf(abs(z_re))
    I2 = max(0.0, (Q - df_q) / Q * 100) if Q > 0 else 0.0
    print(f"\nRandom-Effects Meta-Analysis (k={len(g)}, N={int(n1.sum()+n0.sum())} samples):")
    print(f"  Pooled Hedges' g = {g_re:+.3f} (95% CI: [{g_re-1.96*se_re:+.3f}, {g_re+1.96*se_re:+.3f}]), Z={z_re:+.2f}, P={p_re:.3e}, I^2={I2:.1f}%")

print("\n=================================================================")
print("4. VERIFY scRNA-seq EXPANSION CANDIDATES (GSE165045 & GSE155698)")
print("=================================================================")
for gse in ["GSE165045", "GSE155698"]:
    try:
        prefix = gse[:-3] + "nnn"
        url = f"https://ftp.ncbi.nlm.nih.gov/geo/series/{prefix}/{gse}/suppl/"
        html = urllib.request.urlopen(url, timeout=15).read().decode("utf-8", errors="ignore")
        print(f"--- {gse} suppl files ---")
        for line in html.splitlines():
            if "href=" in line and any(ext in line for ext in [".tar", ".zip", ".gz", ".h5"]):
                print(" ", line.strip()[:130])
    except Exception as ex:
        print(f"  {gse} error: {ex}")
