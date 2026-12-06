import os
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import stats
from scipy.integrate import solve_ivp
import statsmodels.api as sm
import statsmodels.formula.api as smf

os.makedirs("corrected_audit_outputs", exist_ok=True)
trapz_fn = getattr(np, "trapezoid", np.trapz)

print("=================================================================")
print("1. REPLICATE-LEVEL ACINAR CP1K & DETECTION % EXACT AUDIT")
print("=================================================================")
acinar = sc.read_h5ad("acinar_decontx_clean.h5ad")
ano6_idx = list(acinar.var_names).index("Ano6")
ano6_cnt = acinar.X[:, ano6_idx].toarray().flatten() if sp.issparse(acinar.X) else acinar.X[:, ano6_idx].flatten()
acinar.obs["Ano6_Count"] = ano6_cnt
acinar.obs["Ano6_Pos"] = (ano6_cnt > 0).astype(int)

rep_rows = []
for s in ["WT_36", "WT_88", "CER_89", "CER_90"]:
    sub = acinar.obs[acinar.obs["Sample"] == s]
    n_cells = len(sub)
    n_cnt = int(sub["Ano6_Count"].sum())
    n_pos = int(sub["Ano6_Pos"].sum())
    cp1k = (n_cnt / n_cells) * 1000.0
    det = (n_pos / n_cells) * 100.0
    rep_rows.append({
        "Sample": s, "Condition": sub["orig.ident"].iloc[0],
        "Cells": n_cells, "Clean_Ano6": n_cnt, "Ano6_Pos_Cells": n_pos,
        "CP1K": cp1k, "log2_CP1K_p1": np.log2(cp1k + 1.0), "Det_Pct": det
    })
df_rep = pd.DataFrame(rep_rows)
print(df_rep.round(4).to_string(index=False))

wt_r = df_rep[df_rep["Condition"] == "WT"]
cer_r = df_rep[df_rep["Condition"] == "CER"]
t_det, p_det = stats.ttest_ind(cer_r["Det_Pct"], wt_r["Det_Pct"], equal_var=False)
t_cp1k_w, p_cp1k_w = stats.ttest_ind(cer_r["log2_CP1K_p1"], wt_r["log2_CP1K_p1"], equal_var=False)
t_cp1k_s, p_cp1k_s = stats.ttest_ind(cer_r["log2_CP1K_p1"], wt_r["log2_CP1K_p1"], equal_var=True)

df_rep["Is_CER"] = (df_rep["Condition"] == "CER").astype(int)
glm_pois = smf.glm("Clean_Ano6 ~ Is_CER", data=df_rep, family=sm.families.Poisson(),
                   offset=np.log(df_rep["Cells"])).fit()
print(f"\nWelch t-test (Det%):               t = {t_det:.4f}, P = {p_det:.5f}")
print(f"Welch t-test (log2(CP1K+1)):       t = {t_cp1k_w:.4f}, P = {p_cp1k_w:.5f}")
print(f"Student t-test (log2(CP1K+1)):     t = {t_cp1k_s:.4f}, P = {p_cp1k_s:.5f}")
print(f"Poisson cell-offset GLM (CP1K):    log2FC = +{glm_pois.params['Is_CER']/np.log(2):.4f}, P = {glm_pois.pvalues['Is_CER']:.4e}")
df_rep.to_csv("corrected_audit_outputs/replicate_cp1k_audit.csv", index=False)

print("\n=================================================================")
print("2. DUAL 10-DECILE AUDIT: ADM_SCORE vs. DPT_2000HVG (NON-CIRCULAR)")
print("=================================================================")
ac_norm = acinar.copy()
sc.pp.normalize_total(ac_norm, target_sum=1e4)
sc.pp.log1p(ac_norm)
sc.tl.score_genes(ac_norm, gene_list=["Krt8", "Krt18", "Krt19", "Reg3g"], score_name="ADM_Score", use_raw=False)

sc.pp.highly_variable_genes(ac_norm, n_top_genes=2000, flavor="seurat")
ac_norm.var.loc["Ano6", "highly_variable"] = False
ac_hvg = ac_norm[:, ac_norm.var["highly_variable"]].copy()
sc.pp.scale(ac_hvg, max_value=10)
sc.tl.pca(ac_hvg, n_comps=15)
sc.pp.neighbors(ac_hvg, n_neighbors=30, n_pcs=15)
sc.tl.diffmap(ac_hvg, n_comps=10)

prss1_v = ac_norm[:, "Prss1"].X.toarray().flatten() if sp.issparse(ac_norm.X) else ac_norm[:, "Prss1"].X.flatten()
wt_low = np.where((ac_norm.obs["orig.ident"] == "WT") & (ac_norm.obs["ADM_Score"] <= np.percentile(ac_norm.obs["ADM_Score"], 20)))[0]
ac_hvg.uns["iroot"] = int(wt_low[np.argmax(prss1_v[wt_low])])
sc.tl.dpt(ac_hvg, n_dcs=10)

ac_norm.obs["DPT_2000HVG"] = ac_hvg.obs["dpt_pseudotime"].values
sub_ac = ac_norm[np.isfinite(ac_norm.obs["DPT_2000HVG"].values)].copy()

for g in ["Ano6", "Klf6", "Krt19", "Krt8", "Krt18", "Reg3g", "Egr1", "Atf6b", "Elf4", "Rela"]:
    if g in sub_ac.var_names:
        sub_ac.obs[g] = sub_ac[:, g].X.toarray().flatten() if sp.issparse(sub_ac.X) else sub_ac[:, g].X.flatten()
sub_ac.obs["Ano6_Pos"] = (sub_ac.obs["Ano6"] > 0).astype(int)
sub_ac.obs["log10_UMI"] = np.log10(sub_ac.obs["nCount_DecontX"].values + 1.0)

for axis_col, label in [("ADM_Score", "ADM_Score_Decile"), ("DPT_2000HVG", "DPT_2000HVG_Decile")]:
    sub_ac.obs[label] = pd.qcut(sub_ac.obs[axis_col], q=10, labels=False, duplicates="drop")
    dec_df = sub_ac.obs.groupby(label).agg(
        Cells=("Ano6_Pos", "count"),
        WT_Pct=("orig.ident", lambda x: (x == "WT").mean() * 100),
        CER_Pct=("orig.ident", lambda x: (x == "CER").mean() * 100),
        Mean_Axis=(axis_col, "mean"),
        Mean_Krt19=("Krt19", "mean"),
        Mean_Klf6=("Klf6", "mean"),
        Ano6_Det_Pct=("Ano6_Pos", lambda x: x.mean() * 100)
    ).reset_index()
    r_k, p_rk = stats.pearsonr(dec_df["Ano6_Det_Pct"], dec_df["Mean_Klf6"])
    rho_k, p_rhok = stats.spearmanr(dec_df["Ano6_Det_Pct"], dec_df["Mean_Klf6"])
    print(f"\n--- 10 Deciles by {axis_col} (n={len(sub_ac)} cells) ---")
    print(dec_df.round(3).to_string(index=False))
    print(f"Ano6 vs Klf6 ({axis_col} deciles): R2 = {r_k**2:.4f} (P = {p_rk:.3e}) | Spearman rho = {rho_k:.4f} (P = {p_rhok:.3e})")
    dec_df.to_csv(f"corrected_audit_outputs/deciles_{axis_col}.csv", index=False)

print("\n=================================================================")
print("3. TRUE n=1,000 BOOTSTRAP vs. ANALYTICAL HC3 (COVARIATE-ADJUSTED)")
print("=================================================================")
np.random.seed(42)
n_boot = 1000
df_mod = sub_ac.obs.copy()
edges = [
    ("Rela", "Ano6", "Rela -> Ano6"),
    ("Atf6b", "Ano6", "Atf6b -> Ano6"),
    ("Elf4", "Ano6", "Elf4 -> Ano6"),
    ("Ano6", "Klf6", "Ano6 -> Klf6"),
    ("Ano6", "Egr1", "Ano6 -> Egr1"),
    ("Klf6", "Krt8", "Klf6 -> Krt8"),
    ("Klf6", "Krt19", "Klf6 -> Krt19"),
    ("Klf6", "Krt18", "Klf6 -> Krt18"),
    ("Klf6", "Reg3g", "Klf6 -> Reg3g"),
]

# Pre-build sample dummy matrix for fast vectorized OLS bootstrapping
sample_dummies = pd.get_dummies(df_mod["Sample"], drop_first=True, dtype=float).values
n_obs = len(df_mod)
boot_indices = np.random.randint(0, n_obs, size=(n_boot, n_obs))

rows_edge = []
for src, tgt, desc in edges:
    fit = smf.ols(f"{tgt} ~ {src} + log10_UMI + C(Sample)", data=df_mod).fit(cov_type="HC3")
    beta = fit.params[src]
    hc3_lo, hc3_hi = fit.conf_int().loc[src]
    hc3_p = fit.pvalues[src]

    X_full = np.column_stack([np.ones(n_obs), df_mod[src].values, df_mod["log10_UMI"].values, sample_dummies])
    y_full = df_mod[tgt].values
    b_betas = np.empty(n_boot)
    for b in range(n_boot):
        idx = boot_indices[b]
        Xb = X_full[idx]
        yb = y_full[idx]
        coef, *_ = np.linalg.lstsq(Xb, yb, rcond=None)
        b_betas[b] = coef[1]
    boot_lo, boot_hi = np.percentile(b_betas, [2.5, 97.5])
    rows_edge.append({
        "Edge": desc,
        "Beta": round(beta, 4),
        "HC3_95%_CI": f"[{hc3_lo:+.4f}, {hc3_hi:+.4f}]",
        "Boot1000_95%_CI": f"[{boot_lo:+.4f}, {boot_hi:+.4f}]",
        "HC3_P": f"{hc3_p:.3e}",
        "Boot_Sig": "YES" if (boot_lo > 0 or boot_hi < 0) else "NO"
    })
df_edges = pd.DataFrame(rows_edge)
print(df_edges.to_string(index=False))
df_edges.to_csv("corrected_audit_outputs/grn_hc3_vs_boot1000.csv", index=False)

print("\n=================================================================")
print("4. STAGE 5 ODE: EXACT WT STEADY-STATE INIT + 2D SENSITIVITY SWEEP")
print("=================================================================")
def run_ode(is_cer, surge, ptm, Kd_phos=3.0, er_block=0.75, t_max=48.0):
    gamma_m = 0.25; k_tx_wt = gamma_m
    gamma_p_wt = 0.08; k_tl_wt = gamma_p_wt
    k_dephos = 0.60; gamma_klf = 0.50; k_klf_base = gamma_klf
    Kd_unphos = 25.0; n_H = 2.4

    # Exact WT steady-state initialization at t=0
    k_ph_wt = 1.2 * 0.02
    Pp_ss = k_ph_wt / (k_ph_wt + k_dephos + gamma_p_wt)
    P0_ss = 1.0 - Pp_ss
    ca_wt = 0.15
    flux_wt = P0_ss * (ca_wt**n_H)/(ca_wt**n_H + Kd_unphos**n_H) + Pp_ss * (ca_wt**n_H)/(ca_wt**n_H + Kd_phos**n_H)
    Klf6_ss = 1.0 + 6.5 * flux_wt

    def rhs(t, y):
        M, P0, Pp, Klf6 = y
        if not is_cer:
            sw = 0.0; fold_tx = 1.0; tl_eff = 1.0; gamma_p = gamma_p_wt; erk_act = 0.02; ca_uM = 0.15
        else:
            sw = np.exp(-((t - 10.0) / 14.0)**2) if t >= 0.5 else 0.0
            fold_tx = (1.0 + 8.03 * sw) if surge else 1.0
            tl_eff = 1.0 - er_block * sw
            gamma_p = gamma_p_wt * (1.0 + 2.5 * sw)
            erk_act = (2.5 * sw) if ptm else 0.02
            ca_uM = 0.15 + 3.35 * sw
        dM = k_tx_wt * fold_tx - gamma_m * M
        k_ph = 1.2 * erk_act
        dP0 = (k_tl_wt * tl_eff) * M - gamma_p * P0 - k_ph * P0 + k_dephos * Pp
        dPp = k_ph * P0 - (k_dephos + gamma_p) * Pp
        op0 = (ca_uM**n_H) / (ca_uM**n_H + Kd_unphos**n_H)
        opp = (ca_uM**n_H) / (ca_uM**n_H + Kd_phos**n_H)
        flux = P0 * op0 + Pp * opp
        dKlf = k_klf_base * (1.0 + 6.5 * flux) - gamma_klf * Klf6
        return [dM, dP0, dPp, dKlf]

    t_eval = np.linspace(0, t_max, 481)
    sol = solve_ivp(rhs, [0, t_max], [1.0, P0_ss, Pp_ss, Klf6_ss], t_eval=t_eval, method="RK45")
    M_t, P0_t, Pp_t, Klf6_t = sol.y
    P_tot = P0_t + Pp_t
    flux_t = np.array([
        P0_t[i] * ((0.15 + (3.35 * (np.exp(-((t-10.0)/14.0)**2) if (is_cer and t>=0.5) else 0.0)))**n_H) /
        (((0.15 + (3.35 * (np.exp(-((t-10.0)/14.0)**2) if (is_cer and t>=0.5) else 0.0)))**n_H) + Kd_unphos**n_H) +
        Pp_t[i] * ((0.15 + (3.35 * (np.exp(-((t-10.0)/14.0)**2) if (is_cer and t>=0.5) else 0.0)))**n_H) /
        (((0.15 + (3.35 * (np.exp(-((t-10.0)/14.0)**2) if (is_cer and t>=0.5) else 0.0)))**n_H) + Kd_phos**n_H)
        for i, t in enumerate(t_eval)
    ])
    return {
        "Peak_mRNA": round(M_t.max(), 2),
        "Min_Prot": round(P_tot.min(), 2),
        "Peak_Prot": round(P_tot.max(), 2),
        "Peak_pSer157_%": round((Pp_t / P_tot).max() * 100, 1),
        "Peak_Flux": round(flux_t.max(), 4),
        "AUC_48h": round(float(trapz_fn(flux_t, t_eval)), 2),
        "Peak_Klf6": round(Klf6_t.max(), 2)
    }

scenarios = [
    ("1_WT_Homeostasis", False, False, False),
    ("2_CER_No_mRNA_No_PTM", True, False, False),
    ("3_CER_mRNA_Only_H2", True, True, False),
    ("4_CER_PTM_Only_H3", True, False, True),
    ("5_CER_Dual_Synergy_H2+H3", True, True, True),
]
ode_rows = []
for name, c, s, p in scenarios:
    r = run_ode(c, s, p)
    r["Scenario"] = name
    ode_rows.append(r)
df_ode = pd.DataFrame(ode_rows)[["Scenario", "Peak_mRNA", "Min_Prot", "Peak_Prot", "Peak_pSer157_%", "Peak_Flux", "AUC_48h", "Peak_Klf6"]]
print("--- Steady-State-Initialized 5-Scenario ODE Table ---")
print(df_ode.to_string(index=False))
df_ode.to_csv("corrected_audit_outputs/ode_5scenarios_steady_init.csv", index=False)

sweep_rows = []
for kd_p in [1.0, 2.0, 3.0, 5.0, 7.5, 10.0]:
    for er_b in [0.50, 0.65, 0.75, 0.85]:
        r_no = run_ode(True, False, False, Kd_phos=kd_p, er_block=er_b)
        r_h2 = run_ode(True, True, False, Kd_phos=kd_p, er_block=er_b)
        r_h3 = run_ode(True, False, True, Kd_phos=kd_p, er_block=er_b)
        r_du = run_ode(True, True, True, Kd_phos=kd_p, er_block=er_b)
        sweep_rows.append({
            "Kd_phos_uM": kd_p, "ER_Block_%": int(er_b * 100),
            "MinProt_NoMRNA": r_no["Min_Prot"], "MinProt_Dual": r_du["Min_Prot"],
            "AUC_H2_Only": r_h2["AUC_48h"], "AUC_H3_Only": r_h3["AUC_48h"],
            "AUC_Dual": r_du["AUC_48h"],
            "Synergy_vs_H2": round(r_du["AUC_48h"] / max(r_h2["AUC_48h"], 1e-6), 2),
            "Synergy_vs_H3": round(r_du["AUC_48h"] / max(r_h3["AUC_48h"], 1e-6), 2)
        })
df_sweep = pd.DataFrame(sweep_rows)
print("\n--- 2D Sensitivity Sweep (Kd_phos x ER_Block) ---")
print(df_sweep.to_string(index=False))
print(f"\nSynergy_vs_H2 range across all 24 regimes: {df_sweep['Synergy_vs_H2'].min():.2f}x to {df_sweep['Synergy_vs_H2'].max():.2f}x (median {df_sweep['Synergy_vs_H2'].median():.2f}x)")
df_sweep.to_csv("corrected_audit_outputs/ode_sensitivity_sweep.csv", index=False)
print("\n=== ALL CORRECTIONS COMPLETE. SAVED IN corrected_audit_outputs/ ===")
