import os, gzip, io, json, urllib.request, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
os.makedirs("human_arm/results/bulk_meta", exist_ok=True)
os.makedirs("data_raw/human/bulk", exist_ok=True)

def fetch_gz(url, local, timeout=30):
    if not os.path.exists(local):
        print(f"  Downloading {os.path.basename(local)}...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r, open(local, "wb") as out:
            out.write(r.read())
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

print("1. FETCHING CURATED ANO6 PROBE MAPPINGS (mygene.info + GPL annot)...", flush=True)
mg = json.loads(urllib.request.urlopen(
    "https://mygene.info/v3/query?q=symbol:ANO6&species=human&fields=reporter", timeout=20
).read().decode("utf-8"))
rep = mg["hits"][0].get("reporter", {})
all_mg_probes = set()
for k, v in rep.items():
    if isinstance(v, list):
        all_mg_probes.update(str(x) for x in v)
    else:
        all_mg_probes.add(str(v))
# Add already-verified GPL22763 probes
all_mg_probes.update(["A_23_P389118", "A_33_P3286804"])
print(f"  Loaded {len(all_mg_probes)} curated ANO6 probe IDs across platforms.", flush=True)

def find_probes_for_gpl(gpl, expr_index):
    idx_str = set(str(x) for x in expr_index)
    hits = sorted(all_mg_probes & idx_str)
    if hits:
        return hits
    # Fallback: compact .annot.gz (typically 5-15 MB, fast)
    prefix = "GPLnnn" if len(gpl) <= 6 else gpl[:-3] + "nnn"
    if gpl == "GPL6244": prefix = "GPL6nnn"
    if gpl == "GPL17586": prefix = "GPL17nnn"
    annot_url = f"https://ftp.ncbi.nlm.nih.gov/geo/platforms/{prefix}/{gpl}/annot/{gpl}.annot.gz"
    local = f"data_raw/human/bulk/{gpl}.annot.gz"
    try:
        fetch_gz(annot_url, local, timeout=30)
        found = []
        with gzip.open(local, "rt", errors="ignore") as f:
            for line in f:
                if "\tANO6\t" in line or "// ANO6 //" in line or "TMEM16F" in line:
                    pid = line.split("\t")[0].strip()
                    if pid in idx_str:
                        found.append(pid)
        return sorted(set(found))
    except Exception as ex:
        print(f"  {gpl} annot fallback note: {ex}", flush=True)
        return []

def classify_bulk(df_meta):
    txt = df_meta.drop(columns=["GSM"]).astype(str).agg(" ".join, axis=1).str.lower()
    grp = []
    for s in txt:
        if "chronic pancreatitis" in s:
            grp.append("CP")
        elif any(k in s for k in ["adjacent", "non-tumor", "nontumor", "normal", "benign"]):
            grp.append("Control")
        elif any(k in s for k in ["tumor", "pdac", "malignant", "cancer", "adenocarcinoma"]):
            grp.append("PDAC")
        else:
            grp.append("Other")
    return grp

print("\n2. RUNNING 6-COHORT HUMAN BULK PANCREAS META-ANALYSIS...", flush=True)
bulk_cohorts = ["GSE15471", "GSE28735", "GSE62452", "GSE71989", "GSE91035", "GSE143754"]
meta_rows = []
for gse in bulk_cohorts:
    try:
        gpl, dfm, dfe = parse_series_matrix(gse)
        dfe.index = dfe.index.astype(str)
        probes = find_probes_for_gpl(gpl, dfe.index)
        dfm["Group"] = classify_bulk(dfm)
        if not probes:
            print(f"  {gse} ({gpl}): No ANO6 probes matched (index sample: {list(dfe.index[:3])})", flush=True)
            continue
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
            print(f"  Done {gse} ({gpl}): N_Ctrl={len(c_vals)}, N_PDAC={len(p_vals)}, g={hedges_g:+.3f}, P={p_w:.2e}", flush=True)
    except Exception as ex:
        print(f"  {gse} error: {ex}", flush=True)

df_meta_res = pd.DataFrame(meta_rows)
print("\n--- 6-Cohort Human Bulk ANO6 Summary ---")
print(df_meta_res.to_string(index=False))
df_meta_res.to_csv("human_arm/results/bulk_meta/human_6cohort_bulk_ano6_meta.csv", index=False)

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

print("\n3. CHECK scRNA-seq EXPANSION CANDIDATES (GSE165045 & GSE155698)...", flush=True)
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
