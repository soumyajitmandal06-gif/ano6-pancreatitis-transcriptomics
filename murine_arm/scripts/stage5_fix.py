import os
import urllib.request
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

print("=================================================================")
print("1. STAGE 5A: ATOMIC AUDIT OF ALPHAFOLD 3D STRUCTURE (Q6P9J9 / ANO6)")
print("=================================================================")
pdb_file = "AF-Q6P9J9-F1.pdb"
if not os.path.exists(pdb_file) or os.path.getsize(pdb_file) < 10000:
    for ver in ["v4", "v3", "v2"]:
        url = f"https://alphafold.ebi.ac.uk/files/AF-Q6P9J9-F1-model_{ver}.pdb"
        try:
            print(f"Fetching AlphaFold atomic coordinates from {url} ...")
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
            with urllib.request.urlopen(req) as response, open(pdb_file, 'wb') as out_file:
                out_file.write(response.read())
            if os.path.getsize(pdb_file) > 10000:
                print(f"Successfully downloaded {pdb_file} ({os.path.getsize(pdb_file)/1024:.1f} KB)")
                break
        except Exception as e:
            print(f"  -> Failed: {e}")
            continue

if not os.path.exists(pdb_file) or os.path.getsize(pdb_file) < 10000:
    print("WARNING: Could not download PDB file (Network/Firewall block). Skipping 3D atomic audit.")
else:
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
    print(f"Parsed {len(df_pdb)} C-alpha residues from Q6P9J9.")

    diff = coords[:, np.newaxis, :] - coords[np.newaxis, :, :]
    dist_mat = np.sqrt(np.sum(diff**2, axis=-1))
    df_pdb["Neighbors_10A"] = (dist_mat <= 10.0).sum(axis=1) - 1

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
            "Structural_Domain": name, "Residues": f"{start}-{end}",
            "Mean_pLDDT": round(sub["pLDDT"].mean(), 2),
            "Pct_Disordered(<50)": round((sub["pLDDT"] < 50).mean() * 100, 1),
            "Mean_10A_Neighbors": round(sub["Neighbors_10A"].mean(), 2)
        })
    print("\n--- Domain-Level 3D Structural Confidence & Steric Packing ---")
    print(pd.DataFrame(dom_rows).to_string(index=False))

    ca_pocket_res = [624, 669, 703, 706]
    ca_pocket_idx = df_pdb[df_pdb["ResNum"].isin(ca_pocket_res)].index.tolist()
    scrd_idx = df_pdb[(df_pdb["ResNum"] >= 511) & (df_pdb["ResNum"] <= 622)].index.tolist()

    ptm_sites = [49, 157, 230, 875]
    ptm_rows = []
    for rnum in ptm_sites:
        idx = df_pdb[df_pdb["ResNum"] == rnum].index[0]
        row = df_pdb.loc[idx]
        motif_window = seq_str[max(0, rnum-4):min(len(seq_str), rnum+3)]
        dist_to_ca_pocket = dist_mat[idx, ca_pocket_idx].min()
        dist_to_scrd = dist_mat[idx, scrd_idx].min()
        ptm_rows.append({
            "Site": f"{row['AA1']}{rnum}",
            "Flanking_7AA": motif_window,
            "Exact_pLDDT": round(row["pLDDT"], 2),
            "CA_Neighbors_10A": int(row["Neighbors_10A"]),
            "Dist_Ca_Pocket_A": round(dist_to_ca_pocket, 1),
            "Dist_SCRD_A": round(dist_to_scrd, 1)
        })
    print("\n--- Atomic Audit of Candidate Phosphorylation Sites (Q6P9J9) ---")
    print(pd.DataFrame(ptm_rows).to_string(index=False))

print("\n=================================================================")
print("2. STAGE 5B: BIOPHYSICAL ODE SIMULATION OF H2 (DECOUPLING) & H3 (PTM GATING)")
print("=================================================================")

def simulate_ano6_circuit(mode="CER_Dual_H2_H3", t_max=48.0):
    gamma_m = 0.25; k_tx_wt = gamma_m 
    gamma_p_wt = 0.08; k_tl_wt = gamma_p_wt 
    k_dephos = 0.60; gamma_klf = 0.50; k_klf_base = gamma_klf
    
    # Hill Ca2+ gating: 25uM (Unphosphorylated) vs 3.0uM (Phosphorylated)
    Kd_unphos = 25.0; Kd_phos = 3.0; n_H = 2.4
    
    def ode_rhs(t, y):
        M, P0, Pp, Klf6 = y
        if mode == "WT_Baseline":
            fold_tx = 1.0; tl_efficiency = 1.0; gamma_p = gamma_p_wt
            erk_active = 0.02; ca_uM = 0.15
        else:
            stress_wave = np.exp(-((t - 10.0) / 14.0)**2) if t >= 0.5 else 0.0
            fold_tx = 1.0 + 8.03 * stress_wave if "mRNA" in mode or "Dual" in mode else 1.0
            tl_efficiency = 1.0 - 0.75 * stress_wave
            gamma_p = gamma_p_wt * (1.0 + 2.5 * stress_wave)
            erk_active = 2.5 * stress_wave if ("PTM" in mode or "Dual" in mode) else 0.02
            ca_uM = 0.15 + 3.35 * stress_wave
            
        dM_dt = k_tx_wt * fold_tx - gamma_m * M
        k_phos_eff = 1.2 * erk_active
        dP0_dt = (k_tl_wt * tl_efficiency) * M - gamma_p * P0 - k_phos_eff * P0 + k_dephos * Pp
        dPp_dt = k_phos_eff * P0 - (k_dephos + gamma_p) * Pp
        
        op0 = (ca_uM**n_H) / (ca_uM**n_H + Kd_unphos**n_H)
        opp = (ca_uM**n_H) / (ca_uM**n_H + Kd_phos**n_H)
        active_flux = P0 * op0 + Pp * opp
        dKlf6_dt = k_klf_base * (1.0 + 6.5 * active_flux) - gamma_klf * Klf6
        return [dM_dt, dP0_dt, dPp_dt, dKlf6_dt]
        
    t_eval = np.linspace(0, t_max, 481)
    sol = solve_ivp(ode_rhs, [0, t_max], [1.0, 1.0, 0.0, 1.0], t_eval=t_eval, method="RK45")
    
    M_t, P0_t, Pp_t, Klf6_t = sol.y
    P_tot = P0_t + Pp_t
    flux_t = []
    for i, t in enumerate(t_eval):
        ca = 0.15 if mode == "WT_Baseline" else 0.15 + 3.35 * (np.exp(-((t - 10.0) / 14.0)**2) if t >= 0.5 else 0.0)
        op0 = (ca**n_H) / (ca**n_H + Kd_unphos**n_H)
        opp = (ca**n_H) / (ca**n_H + Kd_phos**n_H)
        flux_t.append(P0_t[i] * op0 + Pp_t[i] * opp)
        
    return {
        "Scenario": mode,
        "Peak_mRNA_Fold": round(M_t.max(), 2),
        "Peak_Total_Protein": round(P_tot.max(), 2),
        "Min_Total_Protein": round(P_tot.min(), 2),
        "Peak_pSer157_Frac%": round((Pp_t / P_tot).max() * 100, 1),
        "Peak_Active_Flux": round(np.max(flux_t), 3),
        "Peak_Klf6_Fold": round(Klf6_t.max(), 2)
    }

scenarios = ["WT_Baseline", "CER_mRNA_Only_No_PTM", "CER_PTM_Only_No_mRNA_Surge", "CER_Dual_H2_H3"]
ode_summary = [simulate_ano6_circuit(s) for s in scenarios]
print("\n--- Biophysical ODE Simulation Results (Testing H2 & H3 Across 48h) ---")
print(pd.DataFrame(ode_summary).to_string(index=False))