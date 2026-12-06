import os
import urllib.request
import json
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

print("=================================================================")
print("1. STAGE 5A: ATOMIC AUDIT OF ALPHAFOLD 3D STRUCTURE (Q6P9J9 / ANO6)")
print("=================================================================")
pdb_file = "AF-Q6P9J9-F1.pdb"
if not os.path.exists(pdb_file) or os.path.getsize(pdb_file) < 10000:
    # Try v4 then v3/v2 from EMBL-EBI AlphaFold repository
    for ver in ["v4", "v3", "v2"]:
        url = f"https://alphafold.ebi.ac.uk/files/AF-Q6P9J9-F1-model_{ver}.pdb"
        try:
            print(f"Fetching AlphaFold atomic coordinates from {url} ...")
            urllib.request.urlretrieve(url, pdb_file)
            if os.path.getsize(pdb_file) > 10000:
                print(f"Successfully downloaded {pdb_file} ({os.path.getsize(pdb_file)/1024:.1f} KB)")
                break
        except Exception as e:
            continue

# Parse C-alpha (CA) coordinates and exact pLDDT (B-factor) for all 911 residues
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
                "ResNum": res_seq,
                "AA3": res_name,
                "AA1": aa_3to1.get(res_name, "X"),
                "x": x, "y": y, "z": z,
                "pLDDT": plddt
            })

df_pdb = pd.DataFrame(residues).sort_values("ResNum").reset_index(drop=True)
coords = df_pdb[["x", "y", "z"]].values
seq_str = "".join(df_pdb["AA1"].tolist())
print(f"Parsed {len(df_pdb)} C-alpha residues from Q6P9J9.")

# Compute pairwise 3D distance matrix (in Angstroms) across all 911 residues
diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
dist_mat = np.sqrt(np.sum(diff**2, axis=-1))

# Calculate C-alpha packing density (number of CA atoms within 10 Angstroms, excluding self)
df_pdb["Neighbors_10A"] = (dist_mat <= 10.0).sum(axis=1) - 1

# Evaluate domain-level pLDDT and packing density
domains = [
    ("Cytoplasmic N-Terminus (1-301)", 1, 301),
    ("N-Terminal Disordered Loop (145-170)", 145, 170),
    ("Transmembrane Core (302-858)", 302, 858),
    ("Scrambling Domain SCRD (511-622)", 511, 622),
    ("Cytoplasmic C-Terminus (859-911)", 859, 911)
]
dom_rows = []
for name, start, end in domains:
    sub = df_pdb[(df_pdb["ResNum"] >= start) & (df_pdb["ResNum"] <= end)]
    dom_rows.append({
        "Structural_Domain": name,
        "Residues": f"{start}-{end}",
        "Mean_pLDDT": round(sub["pLDDT"].mean(), 2),
        "Min_pLDDT": round(sub["pLDDT"].min(), 2),
        "Pct_Disordered (<50)": round((sub["pLDDT"] < 50).mean() * 100, 1),
        "Mean_10A_Neighbors": round(sub["Neighbors_10A"].mean(), 2)
    })
print("\n--- Domain-Level 3D Structural Confidence & Steric Packing ---")
print(pd.DataFrame(dom_rows).to_string(index=False))

# Audit the 4 candidate phosphorylation residues and their 3D distance to the SCRD & Ca2+ pocket
# Conserved acidic Ca2+ binding residues in murine Ano6 (TM6-TM8): E624, E669, D703, E706
ca_pocket_res = [624, 669, 703, 706]
ca_pocket_idx = df_pdb[df_pdb["ResNum"].isin(ca_pocket_res)].index.tolist()
scrd_idx = df_pdb[(df_pdb["ResNum"] >= 511) & (df_pdb["ResNum"] <= 622)].index.tolist()

ptm_sites = [49, 157, 230, 875]
ptm_rows = []
for rnum in ptm_sites:
    idx = df_pdb[df_pdb["ResNum"] == rnum].index[0]
    row = df_pdb.loc[idx]
    motif_window = seq_str[max(0, rnum-4):min(len(seq_str), rnum+3)]
    local_11aa_plddt = df_pdb[(df_pdb["ResNum"] >= rnum-5) & (df_pdb["ResNum"] <= rnum+5)]["pLDDT"].mean()
    dist_to_ca_pocket = dist_mat[idx, ca_pocket_idx].min()
    dist_to_scrd = dist_mat[idx, scrd_idx].min()
    ptm_rows.append({
        "Site": f"{row['AA1']}{rnum}",
        "Flanking_7AA": motif_window,
        "Exact_pLDDT": round(row["pLDDT"], 2),
        "Window11_pLDDT": round(local_11aa_plddt, 2),
        "CA_Neighbors_10A": int(row["Neighbors_10A"]),
        "Dist_Ca_Pocket_A": round(dist_to_ca_pocket, 1),
        "Dist_SCRD_A": round(dist_to_scrd, 1)
    })
print("\n--- Atomic Audit of Candidate Phosphorylation Sites on Murine Ano6 (Q6P9J9) ---")
print(pd.DataFrame(ptm_rows).to_string(index=False))

print("\n=================================================================")
print("2. STAGE 5B: BIOPHYSICAL ODE SIMULATION OF H2 (DECOUPLING) & H3 (PTM GATING)")
print("=================================================================")
# Biophysical ODE System (0 to 48 hours of acute pancreatitis):
# State variables:
#   y[0] = M   (Ano6 mRNA, normalized to WT baseline = 1.0)
#   y[1] = P0  (Unphosphorylated membrane Ano6 protein, WT baseline = 1.0)
#   y[2] = Pp  (MAPK/ERK phosphorylated pSer-157 Ano6 protein, WT baseline = 0.0)
#   y[3] = Klf6 (Downstream immediate-early Klf6 mRNA actuator, WT baseline = 1.0)

def simulate_ano6_circuit(mode="CER_Dual_H2_H3", t_max=48.0):
    # Kinetic parameters (h^-1)
    gamma_m = 0.25        # mRNA degradation rate (half-life ~2.8 h)
    k_tx_wt = gamma_m     # WT transcription rate (maintains M_WT = 1.0)
    
    gamma_p_wt = 0.08     # WT membrane protein turnover (half-life ~8.7 h)
    k_tl_wt = gamma_p_wt  # WT translation rate (maintains P_WT = 1.0)
    
    k_dephos = 0.60       # Phosphatase dephosphorylation rate at Ser-157 (h^-1)
    gamma_klf = 0.50      # Klf6 mRNA degradation rate (immediate-early TF, half-life ~1.4 h)
    k_klf_base = gamma_klf
    
    # Hill Ca2+ gating parameters for Ano6 Scramblase / Channel activation
    Kd_unphos = 25.0      # uM Ca2+ required for half-maximal gating of unphosphorylated Ano6
    Kd_phos = 3.0         # uM Ca2+ required after Ser-157 phosphorylation (allosteric shift)
    n_H = 2.4             # Cooperative Hill coefficient across dimeric Ca2+ pocket
    
    def ode_rhs(t, y):
        M, P0, Pp, Klf6 = y
        
        if mode == "WT_Baseline":
            fold_tx = 1.0
            tl_efficiency = 1.0
            gamma_p = gamma_p_wt
            erk_active = 0.02
            ca_uM = 0.15  # Resting cytosolic Ca2+ (150 nM)
        else:
            # Transient Transition-State Impulse Wave (peaks at 3h-18h, attenuates by 36h-48h)
            stress_wave = np.exp(-((t - 10.0) / 14.0)**2) if t >= 0.5 else 0.0
            
            # 1. Transcriptional surge (9.03x per-cell surge from Stage 2)
            fold_tx = 1.0 + 8.03 * stress_wave if "mRNA" in mode or "Dual" in mode else 1.0
            
            # 2. Hypothesis 2: ER Stress (Atf6b/UPR) translational repression (75% drop) + 3.5x faster turnover
            tl_efficiency = 1.0 - 0.75 * stress_wave
            gamma_p = gamma_p_wt * (1.0 + 2.5 * stress_wave)
            
            # 3. Hypothesis 3: MAPK/ERK phosphorylation at Ser-157 IDR loop
            erk_active = 2.5 * stress_wave if ("PTM" in mode or "Dual" in mode) else 0.02
            
            # Pathological Caerulein cytosolic Ca2+ oscillations (3.5 uM peak during acute stress)
            ca_uM = 0.15 + 3.35 * stress_wave
            
        dM_dt = k_tx_wt * fold_tx - gamma_m * M
        
        k_phos_eff = 1.2 * erk_active
        dP0_dt = (k_tl_wt * tl_efficiency) * M - gamma_p * P0 - k_phos_eff * P0 + k_dephos * Pp
        dPp_dt = k_phos_eff * P0 - (k_dephos + gamma_p) * Pp
        
        # Calculate active scramblase/ion flux via Hill equation
        open_prob_0 = (ca_uM**n_H) / (ca_uM**n_H + Kd_unphos**n_H)
        open_prob_p = (ca_uM**n_H) / (ca_uM**n_H + Kd_phos**n_H)
        active_flux = P0 * open_prob_0 + Pp * open_prob_p
        
        # Downstream Klf6 induction driven by active Ano6 Ca2+/scramblase flux
        dKlf6_dt = k_klf_base * (1.0 + 6.5 * active_flux) - gamma_klf * Klf6
        return [dM_dt, dP0_dt, dPp_dt, dKlf6_dt]
        
    t_eval = np.linspace(0, t_max, 481)
    sol = solve_ivp(ode_rhs, [0, t_max], [1.0, 1.0, 0.0, 1.0], t_eval=t_eval, method="RK45")
    
    # Recompute active flux trajectory
    M_t, P0_t, Pp_t, Klf6_t = sol.y
    P_tot = P0_t + Pp_t
    flux_t = []
    for i, t in enumerate(t_eval):
        if mode == "WT_Baseline":
            ca = 0.15
        else:
            sw = np.exp(-((t - 10.0) / 14.0)**2) if t >= 0.5 else 0.0
            ca = 0.15 + 3.35 * sw
        op0 = (ca**n_H) / (ca**n_H + Kd_unphos**n_H)
        opp = (ca**n_H) / (ca**n_H + Kd_phos**n_H)
        flux_t.append(P0_t[i] * op0 + Pp_t[i] * opp)
    flux_t = np.array(flux_t)
    
    return {
        "Scenario": mode,
        "Peak_mRNA_Fold": round(M_t.max(), 2),
        "Min_Total_Protein": round(P_tot.min(), 2),
        "Peak_Total_Protein": round(P_tot.max(), 2),
        "Peak_pSer157_Frac%": round((Pp_t / P_tot).max() * 100, 1),
        "Peak_Active_Flux": round(flux_t.max(), 3),
        "Peak_Klf6_Fold": round(Klf6_t.max(), 2),
        "24h_Total_Protein": round(P_tot[240], 2),
        "24h_Active_Flux": round(flux_t[240], 3)
    }

scenarios = [
    "WT_Baseline",
    "CER_mRNA_Only_No_PTM",
    "CER_PTM_Only_No_mRNA_Surge",
    "CER_Dual_H2_H3"
]
ode_summary = [simulate_ano6_circuit(s) for s in scenarios]
print("\n--- Biophysical ODE Simulation Results (Testing Hypotheses 2 & 3 Across 48h) ---")
print(pd.DataFrame(ode_summary).to_string(index=False))