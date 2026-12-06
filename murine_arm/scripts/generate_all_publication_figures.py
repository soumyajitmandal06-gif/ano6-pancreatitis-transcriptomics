import os
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy import stats
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from scipy.integrate import solve_ivp

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
    "savefig.dpi": 600,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def save_clean(fig, base_name):
    fig.savefig(f"figures/{base_name}.pdf", bbox_inches="tight", pad_inches=0.25)
    fig.savefig(f"figures/{base_name}.png", bbox_inches="tight", pad_inches=0.25, dpi=600)
    plt.close(fig)
    print(f"  -> Saved finalized: figures/{base_name}.png & .pdf")

print("=== GENERATING FINALIZED 4 MAIN + 3 SUPPLEMENTARY FIGURES ===")

# =========================================================================
# FIGURE 1: Compositional Dynamics, DecontX Soup Removal & Simpson's Paradox
# =========================================================================
fig1 = plt.figure(figsize=(15.0, 4.6))
gs1 = gridspec.GridSpec(1, 3, width_ratios=[1.35, 1.25, 1.05], wspace=0.40)

ax1a = fig1.add_subplot(gs1[0])
lineages = ["Acinar", "Ductal", "Macrophage", "Stellate\n(Q -> A)", "Endothelial", "Lymphoid", "Endocrine", "Other\nStromal"]
wt_pct = [16.62, 12.90, 5.80, 34.22, 21.91, 4.12, 2.62, 1.82]
cer_pct = [11.89, 2.58, 47.14, 25.77, 3.77, 6.28, 0.56, 2.02]
x1 = np.arange(len(lineages))
w = 0.36
ax1a.bar(x1 - w/2, wt_pct, w, label="WT (n = 10,653)", color="#2b5c8f")
ax1a.bar(x1 + w/2, cer_pct, w, label="CER (n = 22,177)", color="#d95f02")
ax1a.set_xticks(x1)
ax1a.set_xticklabels(lineages, rotation=30, ha="right")
ax1a.set_ylabel("Percentage of Total Pancreatic Cells (%)")
ax1a.set_title("A. Tissue Compositional Shift\n(8 Harmonized Lineages)", pad=10)
ax1a.set_ylim(0, 53)
ax1a.legend(frameon=False, loc="upper right")

# Panel 1B: Fixed twin-label spacing & x-tick rotation so zero overlap occurs
ax1b = fig1.add_subplot(gs1[1])
comp_lin = ["CER Acinar", "CER Stellate", "CER Ductal", "CER Endothelial", "CER Macrophage"]
raw_lyz2 = [28.15, 31.37, 31.99, 25.48, 94.40]
cln_lyz2 = [0.00, 0.00, 0.00, 0.00, 94.40]
x2 = np.arange(len(comp_lin))
b_raw = ax1b.bar(x2 - w/2, raw_lyz2, w, label="Pre-DecontX (Raw)", color="#9e9ac8")
b_cln = ax1b.bar(x2 + w/2, cln_lyz2, w, label="Post-DecontX (Clean)", color="#31a354")
for i, b in enumerate(b_raw):
    x_pos = b.get_x() + b.get_width()/2 - (0.06 if i == 4 else 0.0)
    y_pos = b.get_height() + (2.0 if i < 4 else 5.5)
    ax1b.text(x_pos, y_pos, f"{b.get_height():.1f}%", ha="center", fontsize=7.0, color="#54278f", fontweight="bold")
for i, b in enumerate(b_cln):
    val = b.get_height()
    lbl = "0.0%" if val == 0 else f"{val:.1f}%"
    x_pos = b.get_x() + b.get_width()/2 + (0.06 if i == 4 else 0.0)
    ax1b.text(x_pos, val + 1.5, lbl, ha="center", fontsize=7.0, fontweight="bold", color="#006d2c")
ax1b.set_xticks(x2)
ax1b.set_xticklabels(comp_lin, rotation=22, ha="right")
ax1b.set_ylabel("Macrophage Marker Lyz2+ Detection (%)")
ax1b.set_title("B. Lineage-Guided DecontX\nAmbient Soup Eradication", pad=10)
ax1b.set_ylim(0, 112)
ax1b.legend(frameon=False, loc="upper left")

ax1c = fig1.add_subplot(gs1[2])
cats = ["Global\nPool\n(WT)", "Global\nPool\n(CER)", "Isolated\nAcinar\n(WT)", "Isolated\nAcinar\n(CER)"]
cp1k_vals = [138.4, 125.6, 6.21, 56.15]
colors_1c = ["#7f7f7f", "#bdbdbd", "#2b5c8f", "#d95f02"]
bars_1c = ax1c.bar(np.arange(len(cats)), cp1k_vals, color=colors_1c, width=0.54)
for b in bars_1c:
    ax1c.text(b.get_x() + b.get_width()/2, b.get_height() + 3.5, f"{b.get_height():.1f}", ha="center", fontsize=8, fontweight="bold")
ax1c.set_xticks(np.arange(len(cats)))
ax1c.set_xticklabels(cats, rotation=0, ha="center")
ax1c.set_ylabel("Clean Ano6 Counts per 1,000 Cells (CP1K)")
ax1c.set_title("C. Resolution of Simpson's Paradox\n(9.03x True Acinar Surge)", pad=10)
ax1c.set_ylim(0, 165)

save_clean(fig1, "Figure1_Compositional_DecontX")

# =========================================================================
# FIGURE 2: Replicate-Level DE, UMI Depth Control & 10-Decile ADM Trajectory
# =========================================================================
fig2 = plt.figure(figsize=(15.0, 4.6))
gs2 = gridspec.GridSpec(1, 3, width_ratios=[1.05, 1.15, 1.35], wspace=0.44)

ax2a = fig2.add_subplot(gs2[0])
rep_labels = ["WT_36\n(Rep 1)", "WT_88\n(Rep 2)", "CER_89\n(Rep 1)", "CER_90\n(Rep 2)", "WT\n1-2.5k\nUMI", "CER\n1-2.5k\nUMI"]
det_vals = [0.82, 0.44, 5.38, 4.66, 0.74, 1.84]
bar_cols = ["#2b5c8f", "#2b5c8f", "#d95f02", "#d95f02", "#4eb3d3", "#fd8d3c"]
b2a = ax2a.bar(np.arange(len(rep_labels)), det_vals, color=bar_cols, width=0.56)
for b in b2a:
    ax2a.text(b.get_x() + b.get_width()/2, b.get_height() + 0.16, f"{b.get_height():.2f}%", ha="center", fontsize=7.5, fontweight="bold")
ax2a.set_xticks(np.arange(len(rep_labels)))
ax2a.set_xticklabels(rep_labels, rotation=0, ha="center", fontsize=7.5)
ax2a.set_ylabel("Acinar Ano6+ Detection (%)")
ax2a.set_title("A. Replicate & Depth-Matched Acinar Surge\n(Welch P = 0.0202 | Robust OR = 2.12x, P = 0.0148)", pad=10)
ax2a.set_ylim(0, 6.4)

ax2b = fig2.add_subplot(gs2[1])
lin_de = ["Acinar\n(Per-Cell CP1K)", "Acinar\n(edgeR TMM)", "Macrophage\n(edgeR TMM)", "Ductal\n(edgeR TMM)", "Stellate\n(edgeR TMM)"]
lfc_vals = [3.175, 0.968, 0.942, 0.232, 0.215]
p_labels = ["GLM P = 0.0084*", "P = 0.0454*", "P = 0.161, ns", "P = 0.305, ns", "P = 0.232, ns"]
cols_2b = ["#b30000", "#d95f02", "#969696", "#969696", "#969696"]
bars_2b = ax2b.barh(lin_de[::-1], lfc_vals[::-1], color=cols_2b[::-1], height=0.54)
for b, pl in zip(bars_2b, p_labels[::-1]):
    ax2b.text(b.get_width() + 0.08, b.get_y() + b.get_height()/2, f"+{b.get_width():.2f} [{pl}]", va="center", fontsize=7.5)
ax2b.set_xlabel("log2 Fold Change (CER vs. WT)")
ax2b.set_title("B. Lineage-Isolated Pseudobulk DE\n(n = 2 WT vs. n = 2 CER Mice)", pad=10)
ax2b.set_xlim(0, 5.1)

ax2c = fig2.add_subplot(gs2[2])
deciles = np.arange(10)
ano6_dec = [0.68, 0.68, 0.46, 0.45, 2.05, 5.67, 8.41, 7.48, 5.23, 1.81]
klf6_dec = [0.227, 0.297, 0.362, 0.454, 0.721, 0.869, 0.982, 0.985, 0.838, 0.441]
krt19_dec = [0.002, 0.014, 0.103, 0.218, 0.663, 1.179, 1.759, 2.079, 2.252, 2.506]

ax2c.plot(deciles, ano6_dec, "-o", color="#d95f02", linewidth=2.2, label="Ano6 Detection (%)")
ax2c.set_xlabel("Non-Circular ADM Score Decile (4,406 Acinar Cells)")
ax2c.set_ylabel("Ano6 Detection (%)", color="#d95f02")
ax2c.tick_params(axis="y", labelcolor="#d95f02")
ax2c.set_xticks(deciles)
ax2c.set_ylim(0, 9.5)

ax2c_r = ax2c.twinx()
ax2c_r.spines["top"].set_visible(False)
ax2c_r.plot(deciles, klf6_dec, "-s", color="#2b5c8f", linewidth=2.0, label="Mean Klf6 (log1p)")
ax2c_r.plot(deciles, krt19_dec, "--^", color="#31a354", linewidth=1.8, label="Mean Krt19 (log1p)")
ax2c_r.set_ylabel("Normalized Expression (log1p CP10K)", color="#2b5c8f")
ax2c_r.set_ylim(0, 2.8)

lines_1, labels_1 = ax2c.get_legend_handles_labels()
lines_2, labels_2 = ax2c_r.get_legend_handles_labels()
ax2c.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left", frameon=False, fontsize=7.5)
ax2c.set_title("C. Transition-State Impulse Wave\n(Ano6-Klf6 Coupling R² = 0.869, P = 8.54e-5)", pad=10)

save_clean(fig2, "Figure2_Pseudobulk_ADM_Trajectory")

# =========================================================================
# FIGURE 3: Covariate-Adjusted GRN Forest Plot & Paracrine Crosstalk Heatmap
# =========================================================================
fig3 = plt.figure(figsize=(14.0, 4.6))
gs3 = gridspec.GridSpec(1, 2, width_ratios=[1.2, 1.15], wspace=0.38)

ax3a = fig3.add_subplot(gs3[0])
edges = [
    "Ano6 -> Klf6 (Primary ADM Actuator)",
    "Ano6 -> Egr1 (Immediate-Early ERK)",
    "Klf6 -> Krt8 (Epithelial Remodeling)",
    "Klf6 -> Krt19 (Ductal Cytoskeleton)",
    "Rela -> Ano6 (Upstream NF-kB Driver)",
    "Atf6b -> Ano6 (ER Stress Post-Transl.)",
    "Elf4 -> Ano6 (Sparse ETS Motif)",
    "Klf6 -> Krt18 (Inverse Subtype Shift)"
]
betas = [0.2813, 0.1273, 0.0575, 0.0367, 0.0253, -0.0111, -0.0139, -0.0511]
ci_low = [0.1238, 0.0096, 0.0195, 0.0090, 0.0029, -0.0241, -0.0623, -0.0902]
ci_high = [0.4388, 0.2449, 0.0956, 0.0643, 0.0476, 0.0018, 0.0346, -0.0121]
p_strs = ["P = 4.65e-4***", "P = 0.0340*", "P = 0.0031**", "P = 0.0093**", "P = 0.0268*", "P = 0.092, ns", "P = 0.574, ns", "P = 0.0103*"]

y_pos = np.arange(len(edges))[::-1]
ax3a.axvline(0, color="black", linestyle="--", linewidth=0.9, alpha=0.7)
for y, b, cl, ch, ps in zip(y_pos, betas, ci_low, ci_high, p_strs):
    col = "#d95f02" if (b > 0 and cl > 0) else ("#2b5c8f" if ch < 0 else "#7f7f7f")
    ax3a.errorbar(b, y, xerr=[[b - cl], [ch - b]], fmt="o", color=col, ecolor=col, elinewidth=2, capsize=3)
    ax3a.text(max(ch, 0) + 0.015, y, f"{b:+.3f} [{ps}]", va="center", fontsize=7.5)
ax3a.set_yticks(y_pos)
ax3a.set_yticklabels(edges, fontsize=8.5)
ax3a.set_xlabel("Covariate-Adjusted Slope Beta (Controlling for log10_UMI & Sample)")
ax3a.set_title("A. Intracellular Covariate-Adjusted Signaling Circuit\n(Analytical MacKinnon-White HC3 95% CIs)", pad=10)
ax3a.set_xlim(-0.12, 0.68)

ax3b = fig3.add_subplot(gs3[1])
lr_mat = np.array([
    [1.9, 0.1, 0.0, 0.0, 0.5, 10.2, 0.1],
    [3.6, 0.7, 0.0, 0.0, 2.0, 43.0, 9.0],
    [32.5, 7.4, 16.5, 9.2, 0.0, 12.0, 39.2],
    [20.6, 4.1, 0.8, 7.4, 0.0, 78.4, 45.1],
    [38.9, 33.6, 43.4, 2.1, 1.3, 0.0, 13.0],
    [26.4, 40.6, 39.3, 1.7, 4.4, 31.1, 37.3]
])
row_labels = ["Acinar (WT)", "Acinar (CER)", "Macrophage (WT)", "Macrophage (CER)", "Stellate (WT)", "Stellate (CER)"]
col_labels = ["Gas6", "Pros1", "Axl", "Mertk", "Tyro3", "Spp1", "Cd44"]
im = ax3b.imshow(lr_mat, cmap="YlOrRd", aspect="auto")
ax3b.set_xticks(np.arange(len(col_labels)))
ax3b.set_xticklabels(col_labels)
ax3b.set_yticks(np.arange(len(row_labels)))
ax3b.set_yticklabels(row_labels)
for r in range(lr_mat.shape[0]):
    for c in range(lr_mat.shape[1]):
        val = lr_mat[r, c]
        txt_col = "white" if val > 40 else "black"
        ax3b.text(c, r, f"{val:.1f}%", ha="center", va="center", color=txt_col, fontsize=7.5, fontweight="bold")
plt.colorbar(im, ax=ax3b, label="DecontX-Clean Cell Detection (%)")
ax3b.set_title("B. Paracrine Scramblase (Gas6/Pros1-Axl/Mertk)\n& Fibrotic Effector Axis (Spp1-Cd44)", pad=10)

save_clean(fig3, "Figure3_GRN_Paracrine_Circuit")

# =========================================================================
# FIGURE 4: AlphaFold v6 Atomic Audit & 48h Biophysical ODE Trajectories
# =========================================================================
fig4 = plt.figure(figsize=(15.2, 4.6))
gs4 = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.15, 1.15], wspace=0.52)

# Panel 4A: Fixed Ser-157 label position so it does not touch the y=50 disorder line
ax4a = fig4.add_subplot(gs4[0])
sites = ["Thr-49\n(DFRTPEF)", "Ser-157*\n(KTRSPFG)", "Lys-230\n(NVNKFGI)", "Thr-875\n(KYLTQKL)"]
plddts = [78.88, 47.66, 80.06, 81.06]
neighbors = [18, 7, 16, 18]
x4 = np.arange(len(sites))
b4_p = ax4a.bar(x4 - w/2, plddts, w, label="Exact pLDDT Score", color="#2b5c8f")
l4_d = ax4a.axhline(50, color="#b30000", linestyle="--", linewidth=1.2, label="Disorder Cutoff (<50)")
for i, b in enumerate(b4_p):
    if i == 1:
        # Place 47.7 cleanly inside the bar below the y=50 dashed line
        ax4a.text(b.get_x() + b.get_width()/2, b.get_height() - 7.5, f"{b.get_height():.1f}", ha="center", fontsize=7.2, color="white", fontweight="bold")
    else:
        ax4a.text(b.get_x() + b.get_width()/2, b.get_height() + 1.8, f"{b.get_height():.1f}", ha="center", fontsize=7.2, color="#2b5c8f", fontweight="bold")
ax4a.set_xticks(x4)
ax4a.set_xticklabels(sites)
ax4a.set_ylabel("AlphaFold v6 pLDDT Confidence", color="#2b5c8f")
ax4a.tick_params(axis="y", labelcolor="#2b5c8f")
ax4a.set_ylim(0, 112)

ax4a_r = ax4a.twinx()
ax4a_r.spines["top"].set_visible(False)
b4_n = ax4a_r.bar(x4 + w/2, neighbors, w, label="10 Å Cα Neighbors", color="#fd8d3c")
for b in b4_n:
    ax4a_r.text(b.get_x() + b.get_width()/2, b.get_height() + 0.5, f"{int(b.get_height())}", ha="center", fontsize=7.2, color="#d95f02", fontweight="bold")
ax4a_r.set_ylabel("Steric Packing (Cα Atoms < 10 Å)", color="#d95f02")
ax4a_r.tick_params(axis="y", labelcolor="#d95f02")
ax4a_r.set_ylim(0, 26)

h1, l1 = ax4a.get_legend_handles_labels()
h2, l2 = ax4a_r.get_legend_handles_labels()
ax4a.legend(h1 + h2, l1 + l2, loc="upper center", frameon=False, fontsize=7.0, ncol=1)
ax4a.set_title("A. AlphaFold v6 Atomic Audit (Q6P9J9)\nSer-157 Exposed IDR (pLDDT=47.66, 7 Neighbors)", pad=10)

def sim_timecourse(is_cer, surge_mrna, enable_ptm, t_max=48.0):
    gamma_m = 0.25; k_tx_wt = gamma_m
    gamma_p_wt = 0.08; k_tl_wt = gamma_p_wt
    k_dephos = 0.60; gamma_klf = 0.50; k_klf_base = gamma_klf
    Kd_unphos = 25.0; Kd_phos = 3.0; n_H = 2.4
    def rhs(t, y):
        M, P0, Pp, Klf6 = y
        sw = 0.0 if not is_cer else (np.exp(-((t - 10.0) / 14.0)**2) if t >= 0.5 else 0.0)
        fold_tx = (1.0 + 8.03 * sw) if (is_cer and surge_mrna) else 1.0
        tl_eff = 1.0 - 0.75 * sw if is_cer else 1.0
        gamma_p = gamma_p_wt * (1.0 + 2.5 * sw) if is_cer else gamma_p_wt
        erk_act = (2.5 * sw) if (is_cer and enable_ptm) else 0.02
        ca_uM = 0.15 + 3.35 * sw if is_cer else 0.15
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
    k_ph_wt = 1.2 * 0.02; Pp_ss = k_ph_wt / (k_ph_wt + k_dephos + gamma_p_wt); P0_ss = 1.0 - Pp_ss; flux_wt = P0_ss*(0.15**n_H)/(0.15**n_H+Kd_unphos**n_H) + Pp_ss*(0.15**n_H)/(0.15**n_H+Kd_phos**n_H); sol = solve_ivp(rhs, [0, t_max], [1.0, P0_ss, Pp_ss, 1.0 + 6.5 * flux_wt], t_eval=t_eval, method="RK45")
    M_t, P0_t, Pp_t, Klf_t = sol.y
    P_tot = P0_t + Pp_t
    flux_t = []
    for i, t in enumerate(t_eval):
        sw = 0.0 if not is_cer else (np.exp(-((t - 10.0) / 14.0)**2) if t >= 0.5 else 0.0)
        ca = 0.15 + 3.35 * sw if is_cer else 0.15
        op0 = (ca**n_H) / (ca**n_H + Kd_unphos**n_H)
        opp = (ca**n_H) / (ca**n_H + Kd_phos**n_H)
        flux_t.append(P0_t[i] * op0 + Pp_t[i] * opp)
    return t_eval, P_tot, np.array(flux_t), Klf_t

t_v, p_wt, f_wt, k_wt = sim_timecourse(False, False, False)
_, p_no, f_no, k_no = sim_timecourse(True, False, False)
_, p_h2, f_h2, k_h2 = sim_timecourse(True, True, False)
_, p_h3, f_h3, k_h3 = sim_timecourse(True, False, True)
_, p_du, f_du, k_du = sim_timecourse(True, True, True)

# Panel 4B: Raised ylim to (0, 2.60) so the legend sits cleanly above the 1.98 peak
ax4b = fig4.add_subplot(gs4[1])
ax4b.plot(t_v, p_wt, ":", color="#7f7f7f", linewidth=1.6, label="1. WT Homeostasis (1.00)")
ax4b.plot(t_v, p_no, "--", color="#b30000", linewidth=2.0, label="2/4. No mRNA Surge (Collapse -> 0.11)")
ax4b.plot(t_v, p_du, "-", color="#2b5c8f", linewidth=2.3, label="3/5. 8.4x mRNA Rescue (Min 0.58, Peak 1.98)")
ax4b.set_xlabel("Time Post-Caerulein Injury (Hours)")
ax4b.set_ylabel("Relative Membrane Ano6 Protein")
ax4b.set_title("B. Hypothesis 2: mRNA Surge Prevents\n89% ER-Stress Protein Collapse", pad=10)
ax4b.set_ylim(0, 2.60)
ax4b.legend(frameon=False, loc="upper left", fontsize=7.2)

ax4c = fig4.add_subplot(gs4[2])
ax4c.plot(t_v, f_h2, "--", color="#31a354", linewidth=1.8, label="3. mRNA Surge Only (AUC = 0.34)")
ax4c.plot(t_v, f_h3, "-.", color="#fd8d3c", linewidth=1.8, label="4. PTM Only, No mRNA (AUC = 2.21)")
ax4c.plot(t_v, f_du, "-", color="#d95f02", linewidth=2.4, label="5. Dual Synergy H2+H3 (AUC = 6.08, 17.9x)")
ax4c.fill_between(t_v, 0, f_du, color="#d95f02", alpha=0.15)
ax4c.set_xlabel("Time Post-Caerulein Injury (Hours)")
ax4c.set_ylabel("Active Scramblase / Ion Flux")
ax4c.set_title("C. Hypothesis 3: Dual mRNA + Ser-157 PTM\nSynergy Amplifies Flux 17.9-Fold", pad=10)
ax4c.set_ylim(0, 0.34)
ax4c.legend(frameon=False, loc="upper right", fontsize=7.2)

save_clean(fig4, "Figure4_AlphaFold_Biophysical_ODE")

# =========================================================================
# SUPPLEMENTARY FIGURE S3: Single-Cell ADM Manifold, Co-Expression & 911-AA Profile
# =========================================================================
figS3 = plt.figure(figsize=(15.2, 4.6))
gsS3 = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.05, 1.35], wspace=0.40)

if os.path.exists("acinar_decontx_clean.h5ad"):
    acinar = sc.read_h5ad("acinar_decontx_clean.h5ad")
    sc.pp.normalize_total(acinar, target_sum=1e4)
    sc.pp.log1p(acinar)
    sc.tl.score_genes(acinar, gene_list=["Krt8", "Krt18", "Krt19", "Reg3g"], score_name="ADM_Score", use_raw=False)

    sc.pp.highly_variable_genes(acinar, n_top_genes=2000, flavor="seurat")
    acinar.var.loc["Ano6", "highly_variable"] = False
    acinar_hvg = acinar[:, acinar.var["highly_variable"]].copy()
    sc.pp.scale(acinar_hvg, max_value=10)
    sc.tl.pca(acinar_hvg, n_comps=15)

    coords_pca = acinar_hvg.obsm["X_pca"][:, :2]
    ano6_vec = acinar[:, "Ano6"].X.toarray().flatten() if sp.issparse(acinar.X) else acinar[:, "Ano6"].X.flatten()
    ano6_pos = ano6_vec > 0

    # Panel S3A: Single-Cell Acinar Manifold (4,406 Cells)
    axS3a = figS3.add_subplot(gsS3[0])
    sc_bg = axS3a.scatter(coords_pca[~ano6_pos, 0], coords_pca[~ano6_pos, 1],
                          c=acinar.obs["ADM_Score"].values[~ano6_pos], cmap="Blues", s=6, alpha=0.45, label="Ano6- Acinar (n=4,261)")
    sc_fg = axS3a.scatter(coords_pca[ano6_pos, 0], coords_pca[ano6_pos, 1],
                          color="#d95f02", edgecolor="black", linewidth=0.3, s=24, alpha=0.95, label="Ano6+ Acinar (n=145)")
    plt.colorbar(sc_bg, ax=axS3a, label="Non-Circular ADM Score")
    axS3a.set_xlabel("Metaplastic Principal Axis 1 (PC1)")
    axS3a.set_ylabel("Metaplastic Principal Axis 2 (PC2)")
    axS3a.set_title("A. Single-Cell Acinar Metaplastic Manifold\n(Ano6+ Cells Enriched in High-ADM State)", pad=10)
    axS3a.legend(frameon=False, loc="upper left", fontsize=7.2)

    # Panel S3B: Direct Single-Cell Co-Expression in Ano6+ vs Ano6- Acinar Cells
    axS3b = figS3.add_subplot(gsS3[1])
    co_genes = ["Klf6", "Egr1", "Krt19", "Krt8"]
    neg_means, pos_means = [], []
    for g in co_genes:
        gv = acinar[:, g].X.toarray().flatten() if sp.issparse(acinar.X) else acinar[:, g].X.flatten()
        neg_means.append(gv[~ano6_pos].mean())
        pos_means.append(gv[ano6_pos].mean())

    x_co = np.arange(len(co_genes))
    b_neg = axS3b.bar(x_co - w/2, neg_means, w, label="Ano6- Acinar (n=4,261)", color="#2b5c8f")
    b_pos = axS3b.bar(x_co + w/2, pos_means, w, label="Ano6+ Acinar (n=145)", color="#d95f02")
    for b in b_neg:
        axS3b.text(b.get_x() + b.get_width()/2, b.get_height() + 0.06, f"{b.get_height():.2f}", ha="center", fontsize=7.0, color="#2b5c8f")
    for b in b_pos:
        axS3b.text(b.get_x() + b.get_width()/2, b.get_height() + 0.06, f"{b.get_height():.2f}", ha="center", fontsize=7.0, fontweight="bold", color="#d95f02")
    axS3b.set_xticks(x_co)
    axS3b.set_xticklabels(co_genes)
    axS3b.set_ylabel("Mean Normalized Expression (log1p CP10K)")
    axS3b.set_title("B. Direct Single-Cell Co-Expression\n(Ano6+ vs. Ano6- Acinar Cells)", pad=10)
    axS3b.set_ylim(0, max(pos_means) * 1.22)
    axS3b.legend(frameon=False, loc="upper left", fontsize=7.2)

    # Panel S3C: Full 911-Residue AlphaFold v6 pLDDT Landscape from AF-Q6P9J9-F1.pdb
    axS3c = figS3.add_subplot(gsS3[2])
    res_nums, plddt_vals = [], []
    with open("AF-Q6P9J9-F1.pdb", "r") as f:
        for line in f:
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                res_nums.append(int(line[22:26].strip()))
                plddt_vals.append(float(line[60:66].strip()))
    res_nums = np.array(res_nums)
    plddt_vals = np.array(plddt_vals)
    smooth_plddt = pd.Series(plddt_vals).rolling(window=7, center=True, min_periods=1).mean().values

    axS3c.axvspan(145, 170, color="#fd8d3c", alpha=0.28, label="N-Term IDR Loop (145-170)")
    axS3c.axvspan(302, 858, color="#2b5c8f", alpha=0.10, label="TM Core (302-858)")
    axS3c.axvspan(511, 622, color="#31a354", alpha=0.22, label="SCRD Domain (511-622)")
    axS3c.plot(res_nums, smooth_plddt, color="#2b5c8f", linewidth=1.4)
    axS3c.axhline(50, color="#b30000", linestyle="--", linewidth=1.0, label="Disorder Threshold (<50)")
    axS3c.scatter([157], [47.66], color="#b30000", s=45, zorder=5)
    axS3c.annotate("Ser-157\n(pLDDT=47.7)", xy=(157, 47.66), xytext=(195, 26),
                   arrowprops=dict(arrowstyle="->", color="#b30000", lw=1.2),
                   fontsize=7.5, fontweight="bold", color="#b30000")
    axS3c.set_xlabel("Murine Ano6 Primary Sequence Residue Position (1 - 911, Q6P9J9)")
    axS3c.set_ylabel("AlphaFold v6 Confidence (pLDDT)")
    axS3c.set_title("C. Full-Length 911-AA Structural Landscape\n(AF-Q6P9J9-F1-model_v6.pdb)", pad=10)
    axS3c.set_xlim(1, 911)
    axS3c.set_ylim(15, 105)
    axS3c.legend(frameon=False, loc="lower right", fontsize=6.8, ncol=2)

    save_clean(figS3, "SuppFigureS3_SingleCell_Manifold_and_3D_Structure")
    print("=== ALL 7 PUBLICATION FIGURES COMPLETED ===")
else:
    print("  -> Skipped SuppFigureS3 (acinar_decontx_clean.h5ad not on disk; Figures 1-4 updated).")
