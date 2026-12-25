import os, json, urllib.request, warnings
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse, stats

warnings.filterwarnings("ignore")
os.makedirs("human_arm/results/audit_patches", exist_ok=True)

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

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n)
    q[order] = np.clip(q_sorted, 0, 1)
    return q

print("=================================================================")
print("PATCH 1: PER-CLUSTER AUDIT OF ACINAR-LABELED CLUSTERS & TYROBP")
print("=================================================================")
ac_mask = (ad.obs["Clean_Lineage"] == "Acinar").values
ac_clusters = sorted(ad.obs.loc[ac_mask, "leiden"].unique(), key=lambda z: int(z))
c_rows = []
for cl in ac_clusters:
    m = (ad.obs["leiden"] == cl).values
    c_rows.append({
        "Cluster": cl, "Cells": int(m.sum()),
        "PDAC_%": round(float((ad.obs.loc[m, "Condition"] == "PDAC").mean() * 100), 1),
        "Med_UMI": round(float(ad.obs.loc[m, "total_counts"].median()), 0),
        "PRSS1_Det%": round(float((get_gene("PRSS1", m) > 0).mean() * 100), 1),
        "CPA1_Det%": round(float((get_gene("CPA1", m) > 0).mean() * 100), 1),
        "KRT19_Det%": round(float((get_gene("KRT19", m) > 0).mean() * 100), 1),
        "PTPRC_Det%": round(float((get_gene("PTPRC", m) > 0).mean() * 100), 1),
        "TYROBP_Det%": round(float((get_gene("TYROBP", m) > 0).mean() * 100), 1),
        "TYROBP_MedCnt": round(float(np.median(get_gene("TYROBP", m))), 2),
        "C1QA_Det%": round(float((get_gene("C1QA", m) > 0).mean() * 100), 1),
        "ANO6_Det%": round(float((get_gene("ANO6", m) > 0).mean() * 100), 1),
    })
df_cl = pd.DataFrame(c_rows)
print(df_cl.to_string(index=False))
df_cl.to_csv("human_arm/results/audit_patches/patch1_acinar_clusters.csv", index=False)

# Strict biologically-verified Acinar gate:
# Must express >=1 mature acinar marker (PRSS1/CPA1/CTRB1/CELA3A > 0)
# AND have zero pan-immune/myeloid doublet signature (PTPRC==0, C1QA==0, C1QB==0, CD68==0)
acin_expr = sum(get_gene(g, ac_mask) for g in ["PRSS1", "CPA1", "CTRB1", "CELA3A"])
imm_expr = sum(get_gene(g, ac_mask) for g in ["PTPRC", "C1QA", "C1QB", "CD68"])
verified_idx = np.where(ac_mask)[0][(acin_expr > 0) & (imm_expr == 0)]
v_mask = np.zeros(ad.n_obs, dtype=bool)
v_mask[verified_idx] = True
v_obs = ad.obs.loc[v_mask].copy()
print(f"\nVerified Acinar (Acinar_markers>0 & PTPRC=C1QA=C1QB=CD68=0): {len(v_obs)} / {ac_mask.sum()} "
      f"(ADJ={(v_obs['Condition']=='ADJ').sum()}, PDAC={(v_obs['Condition']=='PDAC').sum()})")

print("\n=================================================================")
print("PATCH 2: UMI-RESIDUALIZED ADM SCORE, DECILE 9 IDENTITY & PER-DONOR REPLICATION")
print("=================================================================")
duct_m = [g for g in ["KRT8", "KRT19", "SOX9", "EPCAM", "SPP1", "MMP7", "CLU", "TFF1"] if g in var_idx]
acin_m = [g for g in ["PRSS1", "PRSS2", "CPA1", "CPB1", "CTRB1", "CTRB2", "PNLIP", "CELA3A"] if g in var_idx]
umi = v_obs["total_counts"].values
log_umi = np.log1p(umi)

raw_adm = (
    np.mean([np.log1p(get_gene(g, v_mask) / umi * 1e4) for g in duct_m], axis=0)
    - np.mean([np.log1p(get_gene(g, v_mask) / umi * 1e4) for g in acin_m], axis=0)
)
# Residualize ADM_Score against log_umi so UMI depth cannot drive decile rank
slope, intercept = np.polyfit(log_umi, raw_adm, 1)
v_obs["ADM_Raw"] = raw_adm
v_obs["ADM_UMI_Resid"] = raw_adm - (slope * log_umi + intercept)

for g in ["ANO6", "EGR1", "KRT8", "KRT19", "SOX9", "SPP1", "PRSS1", "CPA1",
          "CAMK2D", "PRKCA", "MAPK1", "MAPK3"]:
    v_obs[g] = get_gene(g, v_mask)

v_obs["Decile_Resid"] = pd.qcut(v_obs["ADM_UMI_Resid"], 10, labels=False)
drows = []
for d in range(10):
    sub = v_obs[v_obs["Decile_Resid"] == d]
    tot = sub["total_counts"].sum()
    drows.append({
        "Dec": d, "Cells": len(sub), "Med_UMI": round(float(sub["total_counts"].median()), 0),
        "PRSS1_Det%": round(float((sub["PRSS1"] > 0).mean() * 100), 1),
        "CPA1_Det%": round(float((sub["CPA1"] > 0).mean() * 100), 1),
        "ANO6_Det%": round(float((sub["ANO6"] > 0).mean() * 100), 2),
        "ANO6_CPM": round(float(sub["ANO6"].sum() / tot * 1e6), 2),
        "EGR1_CPM": round(float(sub["EGR1"].sum() / tot * 1e6), 2),
        "CAMK2D_CPM": round(float(sub["CAMK2D"].sum() / tot * 1e6), 2),
        "PRKCA_CPM": round(float(sub["PRKCA"].sum() / tot * 1e6), 2),
    })
df_rdec = pd.DataFrame(drows)
print("--- UMI-Residualized 10-Decile Wave (Verified Acinar) ---")
print(df_rdec.to_string(index=False))
rho, prho = stats.spearmanr(df_rdec["Dec"], df_rdec["ANO6_CPM"])
print(f"UMI-Residualized Peak/D0 ANO6 CPM: {df_rdec['ANO6_CPM'].max()/df_rdec['ANO6_CPM'].iloc[0]:.2f}x | "
      f"Spearman rho={rho:+.3f} (P={prho:.3e})")
df_rdec.to_csv("human_arm/results/audit_patches/patch2_umi_resid_10deciles.csv", index=False)

print("\n--- Per-Donor Within-Donor ADM Wave Replication (No Pooling) ---")
pd_rows = []
for donor in sorted(v_obs["Donor"].unique()):
    sub = v_obs[v_obs["Donor"] == donor].copy()
    if len(sub) < 100:
        continue
    sub["Q"] = pd.qcut(sub["ADM_UMI_Resid"], 5, labels=False)
    q_cpms = [sub[sub["Q"] == q]["ANO6"].sum() / sub[sub["Q"] == q]["total_counts"].sum() * 1e6 for q in range(5)]
    rho_d, p_d = stats.spearmanr(range(5), q_cpms)
    pd_rows.append({
        "Donor": donor, "Cells": len(sub),
        "Q0_CPM": round(q_cpms[0], 2), "Q4_CPM": round(q_cpms[4], 2),
        "Q4/Q0_Fold": round(q_cpms[4] / max(q_cpms[0], 0.1), 2),
        "Spearman_rho": round(rho_d, 3), "P_val": round(p_d, 4)
    })
df_pd = pd.DataFrame(pd_rows)
print(df_pd.to_string(index=False))
df_pd.to_csv("human_arm/results/audit_patches/patch2_per_donor_adm_replication.csv", index=False)

print("\n=================================================================")
print("PATCH 3: HC3 CIRCUIT WITH BH-FDR & PER-DONOR SIGN CONSISTENCY")
print("=================================================================")
cov_df = pd.DataFrame({
    "intercept": 1.0, "log_umi": log_umi,
    "pct_mt": v_obs["pct_counts_mt"].values,
    "is_pdac": (v_obs["Condition"] == "PDAC").astype(float).values,
})
for d in sorted(v_obs["Donor"].unique())[1:]:
    cov_df[f"d_{d}"] = (v_obs["Donor"] == d).astype(float).values
C_base = cov_df.values
lg = {g: np.log1p(v_obs[g].values / umi * 1e4)
      for g in ["ANO6", "EGR1", "KRT8", "KRT19", "SOX9", "SPP1", "CAMK2D", "PRKCA", "MAPK1", "MAPK3"]}

edges = [("ANO6","EGR1"),("ANO6","KRT8"),("ANO6","KRT19"),("ANO6","SOX9"),("ANO6","SPP1"),
         ("CAMK2D","ANO6"),("PRKCA","ANO6"),("MAPK1","ANO6"),("MAPK3","ANO6")]
erows = []
for s, t in edges:
    b, se, tv, pv = hc3_ols(lg[t], np.column_stack([lg[s], C_base]))
    pos_donors, tot_donors = 0, 0
    for donor in sorted(v_obs["Donor"].unique()):
        dm = (v_obs["Donor"] == donor).values
        if dm.sum() < 100:
            continue
        tot_donors += 1
        c_d = np.column_stack([np.ones(dm.sum()), log_umi[dm], v_obs["pct_counts_mt"].values[dm]])
        bd, _, _, _ = hc3_ols(lg[t][dm], np.column_stack([lg[s][dm], c_d]))
        if bd > 0:
            pos_donors += 1
    erows.append({"Edge": f"{s} -> {t}", "Beta_HC3": round(float(b), 5),
                  "t_stat": round(float(tv), 3), "P_raw": float(pv),
                  "Donors_Pos": f"{pos_donors}/{tot_donors}"})
df_e = pd.DataFrame(erows)
df_e["FDR_BH"] = bh_fdr(df_e["P_raw"].values)
df_e["P_raw"] = df_e["P_raw"].map(lambda x: f"{x:.3e}")
df_e["FDR_BH"] = df_e["FDR_BH"].map(lambda x: f"{x:.3e}")
print(df_e.to_string(index=False))
df_e.to_csv("human_arm/results/audit_patches/patch3_hc3_fdr_and_donors.csv", index=False)

print("\n=================================================================")
print("PATCH 5: EXACT UNIPROT CURATED PTMs & 3D DISTANCES (Q6P9J9 vs Q4KMQ2)")
print("=================================================================")
for acc, label in [("Q6P9J9", "Mouse Ano6"), ("Q4KMQ2", "Human ANO6")]:
    try:
        u = urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{acc}.json", timeout=15)
        data = json.loads(u.read().decode("utf-8"))
        ptms = []
        for f in data.get("features", []):
            if f.get("type") == "Modified residue" and "Phospho" in f.get("description", ""):
                pos = f["location"]["start"]["value"]
                ptms.append(f"{pos}:{f['description']}")
        print(f"  {label} ({acc}) UniProt curated phosphosites ({len(ptms)}): {', '.join(ptms[:15])}")
    except Exception as ex:
        print(f"  UniProt {acc} error:", ex)

# Compute exact C-alpha distances to SCRD (525-559) in both AF v6 PDBs if present
for pdb_path, sites, label in [
    ("human_arm/structures/AF-Q4KMQ2-F1-model_v6.pdb", [47, 155, 156], "Human Q4KMQ2"),
    ("data_raw/AF-Q6P9J9-F1-model_v6.pdb", [157], "Mouse Q6P9J9"),
]:
    if not os.path.exists(pdb_path):
        continue
    ca = {}
    with open(pdb_path) as fh:
        for line in fh:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                res = int(line[22:26])
                ca[res] = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    scrd_coords = np.array([ca[r] for r in range(525, 560) if r in ca])
    for s in sites:
        if s in ca and len(scrd_coords) > 0:
            min_d = np.min(np.linalg.norm(scrd_coords - ca[s], axis=1))
            print(f"  {label} residue {s} min C-alpha distance to SCRD (525-559): {min_d:.2f} A")

print("\n=================================================================")
print("SCOUT EXPANDED HUMAN COHORTS ON NCBI GEO (scRNA-seq & BULK)")
print("=================================================================")
candidates = [
    # scRNA-seq
    ("GSE229413", "scRNA-seq: Healthy Organ Donors (13) + PDAC/Adj (19)"),
    ("GSE155698", "scRNA-seq: Steele et al. PDAC (16) + Adj Normal (3)"),
    ("GSE165045", "scRNA-seq: Human Chronic Pancreatitis vs Organ Donor"),
    ("GSE197177", "scRNA-seq: Human PDAC + Adjacent Normal"),
    ("GSE205013", "scRNA-seq: Human PDAC + Normal Pancreas"),
    # Bulk Pancreas Tissue
    ("GSE15471", "Bulk Microarray: 39 Paired PDAC + 39 Normal Pancreas"),
    ("GSE28735", "Bulk Microarray: 45 Paired PDAC + 45 Adjacent Non-Tumor"),
    ("GSE62452", "Bulk Microarray: 69 PDAC + 61 Adjacent Non-Tumor"),
    ("GSE71989", "Bulk Microarray: 14 PDAC + 8 Normal Pancreas"),
    ("GSE143754", "Bulk Microarray: 26 Benign vs Malignant Headmass"),
]
for gse, note in candidates:
    try:
        u = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gds&term={gse}[ACCN]+AND+gse[ETYP]&retmode=json"
        ids = json.loads(urllib.request.urlopen(u, timeout=10).read())["esearchresult"]["idlist"]
        if ids:
            su = f"https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi?db=gds&id={ids[0]}&retmode=json"
            doc = json.loads(urllib.request.urlopen(su, timeout=10).read())["result"][ids[0]]
            print(f"  {gse:10s} | n={doc.get('n_samples', '?'):>3} | {doc.get('gpl', ''):10s} | {doc.get('title', '')[:75]}")
        else:
            print(f"  {gse:10s} | Not found via GDS")
    except Exception as ex:
        print(f"  {gse:10s} | Error: {ex}")
