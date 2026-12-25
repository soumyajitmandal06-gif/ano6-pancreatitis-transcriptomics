import gzip, json, os, urllib.request
import numpy as np
import pandas as pd

os.makedirs("human_arm/results", exist_ok=True)
os.makedirs("data_raw/human", exist_ok=True)

print("=================================================================")
print("1. SCOUTING LIVE NCBI GEO METADATA FOR HUMAN COHORTS")
print("=================================================================")
COHORTS = [
    ("GSE229413", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE229nnn/GSE229413/matrix/GSE229413_series_matrix.txt.gz"),
    ("GSE212966", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE212nnn/GSE212966/matrix/GSE212966_series_matrix.txt.gz"),
    ("GSE143754", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE143nnn/GSE143754/matrix/GSE143754_series_matrix.txt.gz"),
    ("GSE91035",  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE91nnn/GSE91035/matrix/GSE91035_series_matrix.txt.gz"),
]

for gse, url in COHORTS:
    out_gz = f"data_raw/human/{gse}_series_matrix.txt.gz"
    try:
        if not os.path.exists(out_gz):
            urllib.request.urlretrieve(url, out_gz)
        titles, gsms, chars, plat = [], [], [], ""
        with gzip.open(out_gz, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.startswith("!Series_platform_id"):
                    plat = line.strip().split("\t")[1].strip('"')
                elif line.startswith("!Sample_title"):
                    titles = [x.strip('"') for x in line.strip().split("\t")[1:]]
                elif line.startswith("!Sample_geo_accession"):
                    gsms = [x.strip('"') for x in line.strip().split("\t")[1:]]
                elif line.startswith("!Sample_characteristics_ch1"):
                    chars.append([x.strip('"') for x in line.strip().split("\t")[1:]])
                elif line.startswith("!series_matrix_table_begin"):
                    break
        print(f"\n--- {gse} | Platform: {plat} | Samples: {len(titles)} ---")
        df_m = pd.DataFrame({"GSM": gsms, "Title": titles})
        for ci, c_vals in enumerate(chars[:3]):
            if len(c_vals) == len(titles):
                df_m[f"Char_{ci+1}"] = c_vals
        df_m.to_csv(f"human_arm/results/{gse}_sample_manifest.csv", index=False)
        print(df_m.head(15).to_string(index=False))
        if len(df_m) > 15:
            print(f"  ... ({len(df_m)-15} more samples saved in human_arm/results/{gse}_sample_manifest.csv)")
    except Exception as e:
        print(f"\n--- {gse}: fetch note -> {e}")

print("\n=================================================================")
print("2. HUMAN ANO6 (Q4KMQ2, 910 AA) LIVE ALPHAFOLD v6 STRUCTURAL AUDIT")
print("=================================================================")
pdb_h = "data_raw/human/AF-Q4KMQ2-F1.pdb"
if not os.path.exists(pdb_h) or os.path.getsize(pdb_h) < 10000:
    req = urllib.request.Request("https://alphafold.ebi.ac.uk/api/prediction/Q4KMQ2", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        entry = json.loads(resp.read().decode("utf-8"))[0]
    print(f"Resolved Human AlphaFold PDB: {entry['pdbUrl']}")
    urllib.request.urlretrieve(entry["pdbUrl"], pdb_h)

aa3 = {'ALA':'A','ARG':'R','ASN':'N','ASP':'D','CYS':'C','GLN':'Q','GLU':'E','GLY':'G','HIS':'H','ILE':'I',
       'LEU':'L','LYS':'K','MET':'M','PHE':'F','PRO':'P','SER':'S','THR':'T','TRP':'W','TYR':'Y','VAL':'V'}
rows = []
with open(pdb_h) as f:
    for line in f:
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            rows.append({
                "ResNum": int(line[22:26].strip()),
                "AA1": aa3.get(line[17:20].strip(), "X"),
                "x": float(line[30:38]), "y": float(line[38:46]), "z": float(line[46:54]),
                "pLDDT": float(line[60:66])
            })
df_h = pd.DataFrame(rows).sort_values("ResNum").reset_index(drop=True)
seq_h = "".join(df_h["AA1"].tolist())
coords = df_h[["x", "y", "z"]].values
dmat = np.sqrt(np.sum((coords[:, None, :] - coords[None, :, :])**2, axis=-1))
df_h["Neighbors_10A"] = (dmat <= 10.0).sum(axis=1) - 1

print(f"Human ANO6 (Q4KMQ2) length: {len(seq_h)} AA")
# Locate exact orthologous MAPK motif around murine KTRSPFG (Ser-157)
for q_motif in ["KTRSPFG", "TRSPF", "RSPFG", "SPFG"]:
    pos = seq_h.find(q_motif)
    if pos != -1:
        print(f"Exact motif match '{q_motif}' found at 1-indexed residue {pos+1} (context: {seq_h[max(0,pos-3):pos+10]})")
        break

# Audit all cytoplasmic N-term (1-300) [S/T]P MAPK/ERK motifs in human ANO6
print("\n--- Human ANO6 Cytoplasmic N-Terminal [S/T]P Motifs (Residues 1-300) ---")
ca_idx = df_h[df_h["ResNum"].isin([623, 668, 702, 705, 624, 669, 703, 706])].index.tolist()
scrd_idx = df_h[(df_h["ResNum"] >= 510) & (df_h["ResNum"] <= 621)].index.tolist()

motif_rows = []
for i in range(0, 300):
    if seq_h[i] in ("S", "T") and i + 1 < len(seq_h) and seq_h[i+1] == "P":
        rnum = i + 1
        win11 = df_h[(df_h["ResNum"] >= rnum-5) & (df_h["ResNum"] <= rnum+5)]["pLDDT"].mean()
        motif_rows.append({
            "Site": f"{seq_h[i]}{rnum}",
            "Motif_7AA": seq_h[max(0, i-3):i+4],
            "Exact_pLDDT": round(df_h.loc[i, "pLDDT"], 2),
            "Win11_pLDDT": round(win11, 2),
            "Neighbors_10A": int(df_h.loc[i, "Neighbors_10A"]),
            "MinDist_SCRD_A": round(float(dmat[i, scrd_idx].min()), 1)
        })
df_hm = pd.DataFrame(motif_rows)
print(df_hm.to_string(index=False))
df_hm.to_csv("human_arm/results/human_Q4KMQ2_mapk_structural_audit.csv", index=False)
