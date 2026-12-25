import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FIG_DIR = "human_arm/figures"
STEEL = "#2B5C8F"
BRICK = "#C0392B"
TEAL  = "#1F8A70"
AMBER = "#D68910"
SLATE = "#6C7A89"

dec_df = pd.read_csv("human_arm/results/final_meta/cubic_within_donor_deciles_g21_g22.csv")
# Detect cohort column
coh_col = next((c for c in dec_df.columns if "cohort" in c.lower() or "gse" in c.lower()), None)
dec_col = next(c for c in dec_df.columns if "dec" in c.lower())

fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

# Panel A: Within-Donor 10-Decile Trajectories (log2 Fold-Change vs D0)
if coh_col is not None:
    g21 = dec_df[dec_df[coh_col].astype(str).str.contains("212966")].sort_values(dec_col)
    g22 = dec_df[dec_df[coh_col].astype(str).str.contains("229413")].sort_values(dec_col)
else:
    g21 = dec_df.iloc[:10].sort_values(dec_col)
    g22 = dec_df.iloc[10:20].sort_values(dec_col)

d_x = np.arange(10)
for gene, col, mk in [("PRKCA_CPM", BRICK, "o"), ("CAMK2D_CPM", AMBER, "s"), ("ANO6_CPM", STEEL, "^")]:
    if gene in g21.columns:
        v21 = g21[gene].values.astype(float)
        fc21 = np.log2((v21 + 0.5) / (v21[0] + 0.5))
        axA.plot(d_x, fc21, color=col, marker=mk, lw=2.0, markersize=5.2,
                 label=f"{gene.replace('_CPM','')} (GSE212966, active ADM)")
    if gene in g22.columns and len(g22) == 10:
        v22 = g22[gene].values.astype(float)
        fc22 = np.log2((v22 + 0.5) / (v22[0] + 0.5))
        axA.plot(d_x, fc22, color=col, marker=mk, lw=1.4, ls="--", alpha=0.65, markersize=4.2,
                 label=f"{gene.replace('_CPM','')} (GSE229413, healthy)")

axA.axhline(0, color="#333333", lw=0.8, ls=":")
axA.set_xticks(d_x)
axA.set_xticklabels([f"D{i}" for i in range(10)])
axA.set_xlabel("Cubic UMI-Residualized Within-Donor ADM Decile (Mature D0 → High-ADM D9)")
axA.set_ylabel("log₂ Fold-Change vs. D0 (Donor-Weighted Mean CPM)")
axA.set_title("A. Continuous ADM Wave: Kinases Surge Above ANO6", loc="left", pad=8)
axA.legend(frameon=False, loc="upper left", fontsize=7.6, ncol=1)

# Panel B: Direct Mouse vs. Human Dual-Species Regulatory Comparison (TMM log2FC)
comp_labels = [
    "Mouse Ano6\n(GSE188819 CER vs WT,\nedgeR TMM)",
    "Human PRKCA\n(Ser-156 Kinase,\n18 Donors TMM)",
    "Human CAMK2D\n(Ser-155 Kinase,\n18 Donors TMM)",
    "Human ANO6\n(18 Donors,\nTMM Pseudobulk)",
    "Human MAPK1\n(Mouse-Pathway Kinase,\n18 Donors TMM)",
]
vals = [0.968, 1.495, 0.374, -0.393, -0.390]
p_lbls = ["P = 0.045", "P = 0.0012", "P = 0.0015", "P = 0.068 (NS)", "P = 0.0084"]
cols = [TEAL, BRICK, AMBER, STEEL, SLATE]

yb = np.arange(len(comp_labels))
axB.axvline(0, color="#333333", lw=0.9, ls="--")
axB.barh(yb, vals, height=0.58, color=cols, alpha=0.90)
for i, (v, pl) in enumerate(zip(vals, p_lbls)):
    if v >= 0:
        axB.text(v + 0.06, i, f"{v:+.2f} ({pl})", va="center", ha="left", fontsize=8.0, fontweight="bold" if "NS" not in pl else "normal")
    else:
        axB.text(0.06, i, f"{v:+.2f} ({pl})", va="center", ha="left", fontsize=8.0, color="#333333")

axB.set_yticks(yb)
axB.set_yticklabels(comp_labels, fontsize=8.0)
axB.invert_yaxis()
axB.set_xlim(-0.80, 2.55)
axB.set_xlabel("TMM-Normalized log₂ Fold-Change")
axB.set_title("B. Dual-Species Shift: Transcriptional vs. Kinase Gating", loc="left", pad=8)

plt.tight_layout(w_pad=2.2)
fig.savefig(os.path.join(FIG_DIR, "FigH4_WithinDonor_Decile_Trajectories_and_DualSpecies_Synthesis.png"), dpi=600, bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, "FigH4_WithinDonor_Decile_Trajectories_and_DualSpecies_Synthesis.pdf"), bbox_inches="tight")
plt.close(fig)
print("Generated FigH4 (600-DPI PNG + PDF) successfully.")
