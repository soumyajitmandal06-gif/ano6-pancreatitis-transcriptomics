import os, glob, tarfile, tempfile, warnings
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.io
import scipy.sparse as sp
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
OUT_DIR = "human_arm/results/final_audited"
os.makedirs(OUT_DIR, exist_ok=True)

ZYMOGENS = [
    "PRSS1", "PRSS2", "PRSS3", "CPA1", "CPA2", "CPB1",
    "CELA3A", "CELA3B", "CELA2A", "CELA2B", "CTRB1", "CTRB2", "CTRL",
    "PNLIP", "PNLIPRP1", "PNLIPRP2", "AMY2A", "AMY2B", "CLPS", "CEL",
    "PLA2G1B", "REG1A", "REG1B", "REG3A", "SYCN", "GP2"
]
ACINAR_CORE = ["PRSS1", "CPA1", "CTRB1", "CELA3A"]
EXCLUSION = ["PTPRC", "C1QA", "C1QB", "CD68", "COL1A1", "PECAM1"]
ADM_MARKERS = ["SOX9", "KRT19", "KRT8", "KRT18", "SPP1", "EGR1", "CLU", "MMP7"]

PATHWAYS = {
    "AP1_ImmediateEarly_Stress": ["EGR1", "FOS", "FOSB", "JUN", "JUNB", "JUND", "ATF3", "IER2", "KLF6", "ZFP36"],
    "Ca2_PKC_CaMKII_Signaling":  ["CAMK2D", "CAMK2G", "PRKCA", "PRKCB", "CALM1", "CALM2", "ITPR3", "ORAI1", "STIM1", "PLCG2"],
    "ADM_Ductal_Plasticity":     ["SOX9", "KRT19", "KRT8", "KRT18", "SPP1", "CLU", "MMP7", "CFTR", "HNF1B", "ONECUT2"],
    "Membrane_Lipid_Remodeling": ["ANXA1", "ANXA2", "ANXA4", "PLSCR1", "ATP11C", "XKR8", "SMPD1", "CAV1", "FLOT1", "S100A10"],
    "ER_Stress_UPR":             ["HSPA5", "DDIT3", "XBP1", "ATF4", "HERPUD1", "DNAJB9", "PPP1R15A", "ERN1", "EIF2AK3"],
    "NFkB_Inflammation":         ["NFKB1", "NFKBIA", "REL", "RELA", "TNFAIP3", "CXCL1", "CXCL8", "CCL2", "ICAM1", "IL6"],
    "Regulated_Cell_Death":      ["BAX", "BCL2L1", "CASP3", "CASP8", "RIPK1", "RIPK3", "MLKL", "GSDMD", "TP53", "PMAIP1"],
    "Secretory_Zymogen_Core":    ["PRSS1", "CPA1", "CPB1", "CELA3A", "CTRB1", "PNLIP", "AMY2A", "REG1A", "SYCN", "GP2"]
}

def get_gene_vec(X, var_names, gene):
    idx = np.where(var_names == gene)[0]
    if len(idx) == 0:
        return np.zeros(X.shape[0], dtype=np.float64)
    v = X[:, idx[0]]
    return np.asarray(v.todense()).ravel().astype(np.float64) if sp.issparse(v) else np.asarray(v, dtype=np.float64).ravel()

def sum_genes(X, var_names, genes):
    present = [np.where(var_names == g)[0][0] for g in genes if g in var_names]
    if not present:
        return np.zeros(X.shape[0], dtype=np.float64)
    return np.asarray(X[:, present].sum(axis=1)).ravel().astype(np.float64)

def hl_lodo(diffs):
    diffs = np.asarray(diffs, float)
    n = len(diffs)
    walsh = [(diffs[i] + diffs[j]) / 2.0 for i in range(n) for j in range(i, n)]
    hl = float(np.median(walsh))
    p = float(stats.wilcoxon(diffs).pvalue) if np.any(diffs != 0) else 1.0
    lodo = [float(np.median([(diffs[a] + diffs[b]) / 2.0 for a in range(n) if a != k for b in range(a, n) if b != k])) for k in range(n)]
    return hl, min(lodo), max(lodo), p

def dl_meta(betas, ses):
    betas, ses = np.asarray(betas, float), np.asarray(ses, float)
    w = 1.0 / (ses ** 2)
    mu_fe = np.sum(w * betas) / np.sum(w)
    Q = np.sum(w * (betas - mu_fe) ** 2)
    df = len(betas) - 1
    C = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (Q - df) / C) if C > 0 else 0.0
    w_re = 1.0 / (ses ** 2 + tau2)
    mu_re = np.sum(w_re * betas) / np.sum(w_re)
    se_re = np.sqrt(1.0 / np.sum(w_re))
    z = mu_re / se_re
    p = 2.0 * (1.0 - stats.norm.cdf(abs(z)))
    I2 = max(0.0, (Q - df) / Q) * 100.0 if Q > 0 else 0.0
    return mu_re, se_re, z, p, I2

def load_all_3():
    # GSE212966
    ad1 = sc.read_h5ad("data_raw/human/gse212966_verified_clean.h5ad")
    X1 = ad1.raw.X if ad1.raw is not None else ad1.X
    v1 = np.array(ad1.raw.var_names if ad1.raw is not None else ad1.var_names)
    X1 = X1.tocsr() if sp.issparse(X1) else sp.csr_matrix(X1)
    obs1 = ad1.obs.copy()
    dcol = next((c for c in ["Sample", "sample", "Donor", "donor", "GSM", "patient"] if c in obs1.columns), obs1.columns[0])
    obs1["donor"] = obs1[dcol].astype(str)
    if "Condition" in obs1.columns:
        m = (obs1["Condition"].astype(str) == "ADJ").values
        X1, obs1 = X1[m], obs1.iloc[m].copy()
    tot1 = np.asarray(X1.sum(axis=1)).ravel().astype(float)
    mt1 = 100.0 * sum_genes(X1, v1, [g for g in v1 if g.startswith("MT-")]) / np.maximum(tot1, 1.0)
    ver1 = (obs1["Clean_Lineage"].astype(str) == "Acinar").values & (sum_genes(X1, v1, ACINAR_CORE) >= 10) & (sum_genes(X1, v1, EXCLUSION) == 0) & (tot1 >= 500) & (mt1 < 20.0)
    dc1 = pd.Series(obs1["donor"].values[ver1]).value_counts()
    ver1 &= obs1["donor"].isin(set(dc1[dc1 >= 100].index)).values

    # GSE229413
    g22_dir = "data_raw/human/GSE229413_donors"
    meta2 = pd.read_csv(os.path.join(g22_dir, "metadata.txt"), sep=r"\s+", quotechar='"')
    X2 = scipy.io.mmread(glob.glob(os.path.join(g22_dir, "*soupX*mtx.gz"))[0]).T.tocsr()
    f2 = pd.read_csv(os.path.join(g22_dir, "features.tsv.gz"), sep="\t", header=None)
    v2 = f2[1].astype(str).values if f2.shape[1] > 1 else f2[0].astype(str).values
    _, uidx = np.unique(v2, return_index=True); uidx = np.sort(uidx)
    X2, v2 = X2[:, uidx], v2[uidx]
    meta2["donor"] = meta2["patient_id"].astype(str)
    tot2 = np.asarray(X2.sum(axis=1)).ravel().astype(float)
    mt2 = 100.0 * sum_genes(X2, v2, [g for g in v2 if g.startswith("MT-")]) / np.maximum(tot2, 1.0)
    ver2 = (meta2["cell_types"].astype(str) == "Acinar").values & (sum_genes(X2, v2, ACINAR_CORE) >= 10) & (sum_genes(X2, v2, EXCLUSION) == 0) & (tot2 >= 500) & (mt2 < 20.0)
    dc2 = pd.Series(meta2["donor"].values[ver2]).value_counts()
    ver2 &= meta2["donor"].isin(set(dc2[dc2 >= 100].index)).values

    # GSE155698
    tars = [tf for tf in sorted(glob.glob("data_raw/human/GSE155698/*.tar.gz")) if "PBMC" not in os.path.basename(tf).upper()]
    X3_list, obs3_list, v3_ref = [], [], None
    for tf in tars:
        sname = os.path.basename(tf).replace(".tar.gz", "")
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(tf, "r:gz") as tar:
                tar.extractall(tmp)
            mp = glob.glob(os.path.join(tmp, "**", "*matrix.mtx*"), recursive=True)
            filt = [p for p in mp if "filtered" in p.lower()]
            mpath = filt[0] if filt else (mp[0] if mp else None)
            if not mpath:
                continue
            ad = sc.read_10x_mtx(os.path.dirname(mpath), var_names="gene_symbols", cache=False)
            ad.var_names_make_unique()
            X = ad.X.tocsr() if sp.issparse(ad.X) else sp.csr_matrix(ad.X)
            v = np.array(ad.var_names)
            tot = np.asarray(X.sum(axis=1)).ravel().astype(float)
            mt = 100.0 * sum_genes(X, v, [g for g in v if g.startswith("MT-")]) / np.maximum(tot, 1.0)
            zfrac = sum_genes(X, v, ZYMOGENS) / np.maximum(tot, 1.0)
            ver = (sum_genes(X, v, ACINAR_CORE) >= 10) & (sum_genes(X, v, EXCLUSION) == 0) & (tot >= 500) & (mt < 20.0) & (zfrac >= 0.15)
            if ver.sum() >= 100:
                if v3_ref is None:
                    v3_ref = v
                gm = {g: i for i, g in enumerate(v)}
                cidx = [gm[g] for g in v3_ref if g in gm]
                if len(cidx) == len(v3_ref):
                    X3_list.append(X[ver][:, cidx])
                    obs3_list.append(pd.DataFrame({"donor": sname}, index=range(int(ver.sum()))))
    return [
        ("GSE212966", X1[ver1], v1, obs1.iloc[ver1][["donor"]].reset_index(drop=True)),
        ("GSE229413", X2[ver2], v2, meta2.iloc[ver2][["donor"]].reset_index(drop=True)),
        ("GSE155698", sp.vstack(X3_list).tocsr(), v3_ref, pd.concat(obs3_list, ignore_index=True)),
    ]

print("Loading locked 3-cohort verified acinar dataset (20,667 cells, 18 donors)...")
data_3 = load_all_3()

hurdle_rows = []
sc_pw_tables = {}

for cname, X, v, obs in data_3:
    tot = np.asarray(X.sum(axis=1)).ravel().astype(float)
    zym = sum_genes(X, v, [g for g in ZYMOGENS if g in v])
    nz = np.maximum(tot - zym, 1.0)
    zfrac = zym / np.maximum(tot, 1.0)
    mt = 100.0 * sum_genes(X, v, [g for g in v if g.startswith("MT-")]) / np.maximum(tot, 1.0)
    adm_raw = np.mean([np.log1p(get_gene_vec(X, v, g) / np.maximum(tot, 1.0) * 1e4) for g in ADM_MARKERS], axis=0)

    ano6_umi = get_gene_vec(X, v, "ANO6")
    ano6_nz = np.log1p(ano6_umi / nz * 1e4)
    prkca_umi = get_gene_vec(X, v, "PRKCA")
    camk2d_umi = get_gene_vec(X, v, "CAMK2D")
    egr1_umi = get_gene_vec(X, v, "EGR1")

    df_pw = pd.DataFrame({
        "donor": obs["donor"].values,
        "ano6_pos": (ano6_umi > 0).astype(float),
        "ano6_nz": ano6_nz,
        "log_nz_umi": np.log1p(nz),
        "zym_frac": zfrac,
        "mt_pct": mt,
    })
    for pname, glist in PATHWAYS.items():
        pres = [g for g in glist if g in v]
        if pname == "Secretory_Zymogen_Core":
            df_pw[pname] = np.mean([np.log1p(get_gene_vec(X, v, g) / np.maximum(tot, 1.0) * 1e4) for g in pres], axis=0)
        else:
            df_pw[pname] = np.mean([np.log1p(get_gene_vec(X, v, g) / nz * 1e4) for g in pres], axis=0)
    sc_pw_tables[cname] = df_pw

    # Donor-level Two-Part Hurdle (D8-D9 vs D0-D1)
    for d in sorted(obs["donor"].unique()):
        idx = np.where(obs["donor"].values == d)[0]
        x_u = np.log1p(tot[idx])
        adm_r = adm_raw[idx] - np.polyval(np.polyfit(x_u, adm_raw[idx], 3), x_u)
        q20, q80 = np.quantile(adm_r, [0.20, 0.80])
        i0, i9 = idx[adm_r <= q20], idx[adm_r >= q80]

        for gname, gvec in [("ANO6", ano6_umi), ("PRKCA", prkca_umi), ("CAMK2D", camk2d_umi), ("EGR1", egr1_umi)]:
            det0, det9 = 100.0 * np.mean(gvec[i0] > 0), 100.0 * np.mean(gvec[i9] > 0)
            pos0, pos9 = gvec[i0][gvec[i0] > 0], gvec[i9][gvec[i9] > 0]
            nz_pos0 = np.mean(gvec[i0][gvec[i0] > 0] / nz[i0][gvec[i0] > 0] * 1e6) if len(pos0) > 0 else np.nan
            nz_pos9 = np.mean(gvec[i9][gvec[i9] > 0] / nz[i9][gvec[i9] > 0] * 1e6) if len(pos9) > 0 else np.nan
            hurdle_rows.append({
                "cohort": cname, "donor": f"{cname}_{d}", "gene": gname,
                "det_D01": det0, "det_D89": det9, "delta_det_pp": det9 - det0,
                "pos_umi_D01": float(np.mean(pos0)) if len(pos0) > 0 else np.nan,
                "pos_umi_D89": float(np.mean(pos9)) if len(pos9) > 0 else np.nan,
                "log2_pos_nz_fc": float(np.log2((nz_pos9 + 1.0) / (nz_pos0 + 1.0))) if (np.isfinite(nz_pos0) and np.isfinite(nz_pos9)) else np.nan
            })

df_h = pd.DataFrame(hurdle_rows)
print("\n=================================================================")
print("GAP A: TWO-PART HURDLE DECOMPOSITION + 18-DONOR LODO STABILITY (D8-D9 vs D0-D1)")
print("=================================================================")
h_sum = []
for g in ["ANO6", "PRKCA", "CAMK2D", "EGR1"]:
    sub = df_h[df_h["gene"] == g]
    hl_d, lo_d, hi_d, p_d = hl_lodo(sub["delta_det_pp"].values)
    valid_pos = sub["log2_pos_nz_fc"].dropna().values
    hl_i, lo_i, hi_i, p_i = hl_lodo(valid_pos)
    h_sum.append({
        "Gene": g, "N_Donors": len(sub),
        "Med_Det_D01": round(sub["det_D01"].median(), 1),
        "Med_Det_D89": round(sub["det_D89"].median(), 1),
        "HL_Delta_Det_pp": round(hl_d, 2),
        "LODO_Det_Range": f"[{lo_d:+.2f}, {hi_d:+.2f}]",
        "Pos_Det": f"{int((sub['delta_det_pp']>0).sum())}/{len(sub)}",
        "P_Det": p_d,
        "HL_PosCell_NonZym_log2": round(hl_i, 3),
        "P_PosCell": p_i
    })
df_hsum = pd.DataFrame(h_sum)
print(df_hsum.to_string(index=False))

print("\n=================================================================")
print("GAP B: 3-COHORT (20,667-CELL) ANO6+ vs ANO6- PATHWAY MODULE META-ANALYSIS (Zym+UMI+Donor Adj)")
print("=================================================================")
pw_rows = []
for pname in PATHWAYS.keys():
    betas, ses, cb = [], [], {}
    for cname in ["GSE212966", "GSE229413", "GSE155698"]:
        dfc = sc_pw_tables[cname]
        dums = pd.get_dummies(dfc["donor"], drop_first=True, dtype=float)
        Xmat = sm.add_constant(pd.concat([dfc[["ano6_pos", "log_nz_umi", "zym_frac", "mt_pct"]], dums], axis=1))
        fit = sm.OLS(dfc[pname], Xmat).fit(cov_type="HC3")
        betas.append(fit.params["ano6_pos"]); ses.append(fit.bse["ano6_pos"]); cb[cname] = fit.params["ano6_pos"]
    mu, se, z, p, I2 = dl_meta(betas, ses)
    pw_rows.append({
        "Pathway_Module": pname,
        "G21_B": round(cb["GSE212966"], 4), "G22_B": round(cb["GSE229413"], 4), "G15_B": round(cb["GSE155698"], 4),
        "Meta_B": round(mu, 4), "Meta_SE": round(se, 4), "Z": round(z, 2), "P_raw": p, "I2_pct": round(I2, 1)
    })
df_pw_meta = pd.DataFrame(pw_rows).sort_values("Z", ascending=False)
df_pw_meta["FDR_BH"] = multipletests(df_pw_meta["P_raw"], method="fdr_bh")[1]
print(df_pw_meta.to_string(index=False))

df_hsum.to_csv(os.path.join(OUT_DIR, "human_18donor_hurdle_lodo_summary.csv"), index=False)
df_pw_meta.to_csv(os.path.join(OUT_DIR, "human_3cohort_ano6_pathway_module_meta.csv"), index=False)
print("\nSaved Gap A & Gap B locked tables to human_arm/results/final_audited/")
