import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

os.makedirs("human_arm/figures", exist_ok=True)
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# ==============================================================================
# FigH5: CPTAC PDAC Reciprocal ERK/MAPK Phospho-Switch + GSE212966 Donor Concordance
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.9), gridspec_kw={"width_ratios": [1.05, 1.0]})

prots = ["MAPK3", "MAPK1", "CAMK2D", "PRKCA", "RELA", "NFKB1", "PRKACA", "SOX9"]
s256 = [-0.4047, -0.3226, -0.2463, -0.1352, -0.0962, 0.0567, 0.1699, 0.1743]
s909 = [0.2251, 0.3816, 0.1229, 0.1372, 0.0281, 0.2535, -0.0027, -0.1141]
fdr256 = ["***", "**", "*", "", "", "", "†", "†"]
fdr909 = ["†", "**", "", "", "", "†", "", ""]

y = np.arange(len(prots))
h = 0.36
ax1.barh(y + h/2, s256, height=h, color="#1F4E79", label="ANO6 pSer-256 (n=121)")
ax1.barh(y - h/2, s909, height=h, color="#C55A11", label="ANO6 pSer-909 (n=87)")
ax1.axvline(0, color="#333333", lw=0.9)
ax1.set_yticks(y)
ax1.set_yticklabels(prots, fontweight="bold")
ax1.set_xlabel("Composition-Adjusted Spearman ρ (Site ~ ANO6 + PRSS1 + KRT19)")
ax1.set_title("A. CPTAC PDAC Reciprocal ERK/MAPK Switch", loc="left", pad=28)
ax1.set_xlim(-0.52, 0.50)

for i in range(len(prots)):
    if fdr256[i]:
        dx = -0.02 if s256[i] < 0 else 0.015
        ha = "right" if s256[i] < 0 else "left"
        ax1.text(s256[i] + dx, y[i] + h/2, fdr256[i], va="center", ha=ha, fontsize=9, fontweight="bold", color="#1F4E79")
    if fdr909[i]:
        dx = -0.02 if s909[i] < 0 else 0.015
        ha = "right" if s909[i] < 0 else "left"
        ax1.text(s909[i] + dx, y[i] - h/2, fdr909[i], va="center", ha=ha, fontsize=9, fontweight="bold", color="#C55A11")

ax1.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, frameon=False, fontsize=8.5)
ax1.text(0.0, -0.17, "BH-FDR: *** <0.001, ** <0.01, * <0.05, † <0.10 (borderline)", transform=ax1.transAxes, fontsize=8, color="#555555")

ligs = ["HSP90AA1", "VEGFA", "HMGB1", "APOE", "HLA-E", "HLA-C", "PTGES3", "APP"]
donors = ["ADJ1\n(n=627)", "ADJ3\n(n=783)", "ADJ4\n(n=786)", "ADJ5\n(n=772)"]
mat = np.array([
    [0.173, 0.126, 0.115, 0.121],
    [0.157, 0.046, 0.049, 0.095],
    [0.194, 0.030, 0.101, 0.014],
    [0.059, 0.015, 0.059, 0.069],
    [0.122, 0.008, 0.025, 0.066],
    [0.136, -0.003, 0.030, 0.155],
    [0.078, -0.032, 0.109, 0.050],
    [0.021, -0.012, 0.125, 0.064],
])
conc_lbl = ["4/4", "4/4", "4/4", "4/4", "4/4", "3/4", "3/4", "3/4"]
sig_mask = np.array([
    [True, False, False, True],
    [True, False, False, False],
    [True, False, False, False],
    [True, False, False, False],
    [True, False, False, False],
    [True, False, False, True],
    [False, False, True, False],
    [False, False, True, False],
])

norm = TwoSlopeNorm(vmin=-0.06, vcenter=0.0, vmax=0.20)
im = ax2.imshow(mat, cmap="RdBu_r", norm=norm, aspect="auto")
ax2.set_xticks(np.arange(len(donors)))
ax2.set_xticklabels(donors, fontsize=8.5)
ax2.set_yticks(np.arange(len(ligs)))
ax2.set_yticklabels([f"{l} ({c})" for l, c in zip(ligs, conc_lbl)], fontweight="bold", fontsize=8.8)
ax2.set_title("B. GSE212966 Per-Donor ADM-Adj. Ligands", loc="left", pad=28)

for i in range(len(ligs)):
    for j in range(len(donors)):
        val = mat[i, j]
        star = "*" if sig_mask[i, j] else ""
        txt_col = "white" if val > 0.13 else "#111111"
        ax2.text(j, i, f"{val:+.2f}{star}", ha="center", va="center", fontsize=8.2, color=txt_col, fontweight="bold" if star else "normal")

cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
cbar.set_label("ADM-Adj. β (ANO6+ vs ANO6−)", fontsize=8.5)
ax2.text(0.0, -0.17, "* Individual donor HC3 OLS P < 0.05; labels show donor sign concordance", transform=ax2.transAxes, fontsize=8, color="#555555")

plt.tight_layout(w_pad=2.4)
fig.savefig("human_arm/figures/FigH5_HumanOnly.png", dpi=600, bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# FigH6: GSE254829 Ultra-Pure CODA Acinar Spatial Audit + AF3 Homodimer Model-Level (n=5)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.9), gridspec_kw={"width_ratios": [1.08, 1.02]})

sp_genes = ["APP", "EPCAM", "HSP90AA1", "MMP7", "NFKB1", "HMGB1", "NFKBIA", "SPP1", "KRT7", "PRSS1", "CPA1"]
sp_betas = [0.0902, 0.0674, 0.0660, 0.0647, 0.0617, 0.0458, 0.0457, 0.0406, 0.0367, -0.0422, -0.0431]
sp_conc = ["5/6", "5/6", "4/6", "5/6", "6/6", "5/6", "6/6", "5/6", "5/6", "6/6", "6/6"]
sp_stars = ["***", "**", "*", "***", "***", "*", "**", "*", "**", "***", "***"]
sp_colors = ["#2B6CB0" if b > 0 else "#C53030" for b in sp_betas]

y = np.arange(len(sp_genes))
ax1.barh(y, sp_betas, color=sp_colors, height=0.65, edgecolor="none")
ax1.axvline(0, color="#333333", lw=0.9)
ax1.set_yticks(y)
ax1.set_yticklabels(sp_genes, fontweight="bold", fontsize=9)
ax1.invert_yaxis()
ax1.set_xlabel("Continuous ANO6 Slope β (UMI + Slide Adj., 5×5 Tile Cluster SE)")
ax1.set_title("A. GSE254829 Ultra-Pure CODA Acini (n = 4,123)", loc="left", pad=28)
ax1.set_xlim(-0.082, 0.135)

for i, (b, c, st) in enumerate(zip(sp_betas, sp_conc, sp_stars)):
    if b > 0:
        ax1.text(b + 0.003, i, f"{st} ({c})", va="center", ha="left", fontsize=8.3, color="#1A365D", fontweight="bold")
    else:
        ax1.text(b - 0.003, i, f"({c}) {st}", va="center", ha="right", fontsize=8.3, color="#742A2A", fontweight="bold")

ax1.text(0.0, -0.17, "All 11 genes BH-FDR < 0.04 (664 tiles); badges = slide sign concordance (6 slides)", transform=ax1.transAxes, fontsize=7.9, color="#555555")

metrics = ["S156\npLDDT", "S256\npLDDT", "S156–ChB\ntrans (Å)", "S156–SCRD\ncis (Å)", "SCRD–TM6\ngate (Å)"]
wt_vals = [50.30, 73.76, 16.99, 37.91, 12.32]
wt_sd   = [0.38,  0.12,  0.40,  0.42,  0.07]
p2_vals = [51.47, 77.17, 16.87, 38.14, 12.32]
p2_sd   = [0.54,  0.26,  0.81,  0.27,  0.07]
db_vals = [63.86, 68.71, 12.34, 35.83, 12.32]
db_sd   = [1.07,  0.56,  0.21,  0.20,  0.05]
sig_db  = ["**", "**", "**", "**", "ns"]

x = np.arange(len(metrics))
w = 0.25
ax2.bar(x - w, wt_vals, width=w, yerr=wt_sd, capsize=2.5, color="#718096", label="WT + 4Ca²⁺")
ax2.bar(x,     p2_vals, width=w, yerr=p2_sd, capsize=2.5, color="#2B6CB0", label="pS256 + 4Ca²⁺")
ax2.bar(x + w, db_vals, width=w, yerr=db_sd, capsize=2.5, color="#DD6B20", label="pS156+pS256")

ax2.set_xticks(x)
ax2.set_xticklabels(metrics, fontsize=8.0, fontweight="bold")
ax2.set_ylabel("pLDDT Score or Distance (Å)")
ax2.set_title("B. AF3 Human ANO6 Homodimer (n = 5 Seeds)", loc="left", pad=28)
ax2.set_ylim(0, 92)

for i, st in enumerate(sig_db):
    top = max(wt_vals[i]+wt_sd[i], p2_vals[i]+p2_sd[i], db_vals[i]+db_sd[i])
    col = "#C05621" if st == "**" else "#666666"
    ax2.text(x[i], top + 2.2, st, ha="center", va="bottom", fontsize=9, fontweight="bold", color=col)

ax2.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=3, frameon=False, fontsize=8.1)
ax2.text(0.0, -0.17, "Exact n=5 Mann-Whitney (Dual vs WT & pS256): ** P = 0.00794; ipTM=0.78, pTM=0.81", transform=ax2.transAxes, fontsize=7.9, color="#555555")

plt.tight_layout(w_pad=2.4)
fig.savefig("human_arm/figures/FigH6_HumanOnly.png", dpi=600, bbox_inches="tight")
plt.close(fig)
print("Saved 600-DPI FigH5_HumanOnly.png and FigH6_HumanOnly.png.")
