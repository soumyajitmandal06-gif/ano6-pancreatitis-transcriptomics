import os
import json
import urllib.request
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

print("=================================================================")
print("1. STAGE 5A: FETCHING LIVE ALPHAFOLD STRUCTURE VIA EBI REST API")
print("=================================================================")
pdb_file = "AF-Q6P9J9-F1.pdb"

if not os.path.exists(pdb_file) or os.path.getsize(pdb_file) < 10000:
    api_url = "https://alphafold.ebi.ac.uk/api/prediction/Q6P9J9"
    print(f"Querying official EMBL-EBI AlphaFold API: {api_url} ...")
    req = urllib.request.Request(api_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        api_data = json.loads(resp.read().decode("utf-8"))
    
    entry = api_data[0] if isinstance(api_data, list) else api_data
    pdb_url = entry.get("pdbUrl")
    print(f"Resolved live PDB URL: {pdb_url}")
    
    req_pdb = urllib.request.Request(pdb_url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req_pdb) as resp_p, open(pdb_file, "wb") as out_f:
        out_f.write(resp_p.read())
    print(f"Successfully downloaded {pdb_file} ({os.path.getsize(pdb_file)/1024:.1f} KB)")

aa_3to1 = {
    'ALA':'A', 'ARG':'R', 'ASN':'N', 'ASP':'D', 'CYS':'C', 'GLN':'Q', 'GLU':'E',
    'GLY':'G', 'HIS':'H', 'ILE':'I', 'LEU':'L', 'LYS':'K', 'MET':'M', 'PHE':'F',
    'PRO':'P', 'SER':'S', 'THR':'T', 'TRP':'W', 'TYR':'Y', 'VAL':'V'
}

residues = []
with open(pdb_file, "r") as f:
    for line in f:
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            res_name = line[17:20].strip()
            res_seq = int(line[22:26].strip())
            x = float(line[30:38].strip())
            y = float(line[38:46].strip())
            z = float(line[46:54].strip())
            plddt = float(line[60:66].strip())
            residues.append({
                "ResNum": res_seq, "AA3": res_name, "AA1": aa_3to1.get(res_name, "X"),
                "x": x, "y": y, "z": z, "pLDDT": plddt
            })

df_pdb = pd.DataFrame(residues).sort_values("ResNum").reset_index(drop=True)
coords = df_pdb[["x", "y", "z"]].values
seq_str = "".join(df_pdb["AA1"].tolist())
print(f"Verified {len(df_pdb)} C-alpha residues from murine Ano6 (Q6P9J9).")

# Pairwise 3D Euclidean distance matrix (Angstroms)
diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
dist_mat = np.sqrt(np.sum(diff**2, axis=-1))
df_pdb["Neighbors_10A"] = (dist_mat <= 10.0).sum(axis=1) - 1

domains = [
    ("Cytoplasmic N-Terminus (1-301)", 1, 301),
    ("N-Terminal Regulatory IDR Loop (145-170)", 145, 170),
    ("Transmembrane Core (302-858)", 302, 858),
    ("Scrambling Domain SCRD (511-622)", 511, 622),
    ("Cytoplasmic C-Terminus (859-911)", 859, 911)
]
dom_rows = []
for name, start, end in domains:
    sub = df_pdb[(df_pdb["ResNum"] >= start) & (df_pdb["ResNum"] <= end)]
    dom_rows.append({
        "Structural_Domain": name, "Residues": f"{start}-{end}",
        "Mean_pLDDT": round(sub["pLDDT"].mean(), 2),
        "Min_pLDDT": round(sub["pLDDT"].min(), 2),
        "Pct_Disordered(<50)": round((sub["pLDDT"] < 50).mean() * 100, 1),
        "Mean_10A_Neighbors": round(sub["Neighbors_10A"].mean(), 2)
    })
print("\n--- Domain-Level 3D Structural Confidence & Steric Packing ---")
print(pd.DataFrame(dom_rows).to_string(index=False))

# Conserved Ca2+-binding pocket residues in TM6-TM8 (E624, E669, D703, E706) & SCRD (511-622)
ca_pocket_idx = df_pdb[df_pdb["ResNum"].isin([624, 669, 703, 706])].index.tolist()
scrd_idx = df_pdb[(df_pdb["ResNum"] >= 511) & (df_pdb["ResNum"] <= 622)].index.tolist()

ptm_sites = [49, 157, 230, 875]
ptm_rows = []
for rnum in ptm_sites:
    idx = df_pdb[df_pdb["ResNum"] == rnum].index[0]
    row = df_pdb.loc[idx]
    motif_window = seq_str[max(0, rnum-4):min(len(seq_str), rnum+3)]
    win11_plddt = df_pdb[(df_pdb["ResNum"] >= rnum-5) & (df_pdb["ResNum"] <= rnum+5)]["pLDDT"].mean()
    dist_ca = dist_mat[idx, ca_pocket_idx].min()
    dist_scrd = dist_mat[idx, scrd_idx].min()
    ptm_rows.append({
        "Site": f"{row['AA1']}{rnum}",
        "Motif_7AA": motif_window,
        "Exact_pLDDT": round(row["pLDDT"], 2),
        "Window11_pLDDT": round(win11_plddt, 2),
        "CA_Neighbors_10A": int(row["Neighbors_10A"]),
        "Dist_Ca_Pocket_A": round(dist_ca, 1),
        "Dist_SCRD_A": round(dist_scrd, 1)
    })
print("\n--- Atomic Audit of Candidate Phosphorylation Sites on Murine Ano6 (Q6P9J9) ---")
print(pd.DataFrame(ptm_rows).to_string(index=False))

print("\n=================================================================")
print("2. STAGE 5B: CORRECTED BIOPHYSICAL ODE SIMULATION (EXPLICIT BOOLEANS)")
print("=================================================================")

def run_ode_scenario(name, is_cer_stress, surge_mrna, enable_ptm, t_max=48.0):
    gamma_m = 0.25        # mRNA degradation rate (h^-1, t_1/2 = 2.77 h)
    k_tx_wt = gamma_m     # WT transcription rate
    gamma_p_wt = 0.08     # WT membrane protein turnover (h^-1, t_1/2 = 8.66 h)
    k_tl_wt = gamma_p_wt  # WT translation rate
    k_dephos = 0.60       # Phosphatase dephosphorylation rate at Ser-157 (h^-1)
    gamma_klf = 0.50      # Klf6 mRNA turnover (h^-1, immediate-early TF)
    k_klf_base = gamma_klf
    
    # Hill Ca2+ gating constants
    Kd_unphos = 25.0      # uM Ca2+ required for unphosphorylated Ano6
    Kd_phos = 3.0         # uM Ca2+ required for pSer-157 phosphorylated Ano6
    n_H = 2.4             # Hill coefficient
    
    def ode_rhs(t, y):
        M, P0, Pp, Klf6 = y
        if not is_cer_stress:
            sw = 0.0
            fold_tx = 1.0
            tl_eff = 1.0
            gamma_p = gamma_p_wt
            erk_act = 0.02
            ca_uM = 0.15
        else:
            # Transition-state impulse wave peaking during acute metaplastic remodeling
            sw = np.exp(-((t - 10.0) / 14.0)**2) if t >= 0.5 else 0.0
            fold_tx = (1.0 + 8.03 * sw) if surge_mrna else 1.0
            tl_eff = 1.0 - 0.75 * sw                  # 75% ER stress translational block (H2)
            gamma_p = gamma_p_wt * (1.0 + 2.5 * sw)   # 3.5x accelerated turnover in AP (H2)
            erk_act = (2.5 * sw) if enable_ptm else 0.02 # MAPK/ERK phosphorylation at Ser-157 (H3)
            ca_uM = 0.15 + 3.35 * sw                  # 3.5 uM pathological Ca2+ oscillation
            
        dM_dt = k_tx_wt * fold_tx - gamma_m * M
        k_phos = 1.2 * erk_act
        dP0_dt = (k_tl_wt * tl_eff) * M - gamma_p * P0 - k_phos * P0 + k_dephos * Pp
        dPp_dt = k_phos * P0 - (k_dephos + gamma_p) * Pp
        
        op0 = (ca_uM**n_H) / (ca_uM**n_H + Kd_unphos**n_H)
        opp = (ca_uM**n_H) / (ca_uM**n_H + Kd_phos**n_H)
        flux = P0 * op0 + Pp * opp
        
        dKlf6_dt = k_klf_base * (1.0 + 6.5 * flux) - gamma_klf * Klf6
        return [dM_dt, dP0_dt, dPp_dt, dKlf6_dt]
        
    t_eval = np.linspace(0, t_max, 481)
    k_ph_wt = 1.2 * 0.02
    Pp_ss = k_ph_wt / (k_ph_wt + k_dephos + gamma_p_wt)
    P0_ss = 1.0 - Pp_ss
    flux_wt = P0_ss * (0.15**n_H)/(0.15**n_H + Kd_unphos**n_H) + Pp_ss * (0.15**n_H)/(0.15**n_H + Kd_phos**n_H)
    sol = solve_ivp(ode_rhs, [0, t_max], [1.0, P0_ss, Pp_ss, 1.0 + 6.5 * flux_wt], t_eval=t_eval, method="RK45")
    M_t, P0_t, Pp_t, Klf6_t = sol.y
    P_tot = P0_t + Pp_t
    
    flux_t = []
    for i, t in enumerate(t_eval):
        sw = 0.0 if not is_cer_stress else (np.exp(-((t - 10.0) / 14.0)**2) if t >= 0.5 else 0.0)
        ca = 0.15 + 3.35 * sw
        op0 = (ca**n_H) / (ca**n_H + Kd_unphos**n_H)
        opp = (ca**n_H) / (ca**n_H + Kd_phos**n_H)
        flux_t.append(P0_t[i] * op0 + Pp_t[i] * opp)
    flux_t = np.array(flux_t)
    
    return {
        "Scenario": name,
        "Peak_mRNA": round(M_t.max(), 2),
        "Min_Protein": round(P_tot.min(), 2),
        "Peak_Protein": round(P_tot.max(), 2),
        "Peak_pSer157_%": round((Pp_t / P_tot).max() * 100, 1),
        "Peak_Active_Flux": round(flux_t.max(), 4),
        "Integrated_Flux_AUC": round(np.trapz(flux_t, t_eval), 2),
        "Peak_Klf6_Fold": round(Klf6_t.max(), 2)
    }

configs = [
    ("1_WT_Homeostasis",                  False, False, False),
    ("2_CER_No_mRNA_No_PTM",              True,  False, False),
    ("3_CER_mRNA_Surge_Only (H2 Only)",   True,  True,  False),
    ("4_CER_PTM_Only_No_mRNA (H3 Only)",  True,  False, True),
    ("5_CER_Dual_Synergy (H2 + H3)",      True,  True,  True)
]

df_ode = pd.DataFrame([run_ode_scenario(*c) for c in configs])
print("\n--- Corrected Biophysical ODE Simulation Results (0h to 48h) ---")
print(df_ode.to_string(index=False))