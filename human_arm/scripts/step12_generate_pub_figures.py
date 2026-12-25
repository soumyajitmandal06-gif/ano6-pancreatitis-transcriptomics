import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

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
os.makedirs(FIG_DIR, exist_ok=True)

STEEL = "#2B5C8F"
BRICK = "#C0392B"
SLATE = "#6C7A89"
TEAL  = "#1F8A70"
AMBER = "#D68910"

df_norm = pd.read_csv("human_arm/results/final_audited/human_3cohort_d89_vs_d01_locked.csv")
df_hurd = pd.read_csv("human_arm/results/final_audited/human_18donor_hurdle_lodo_summary.csv")
df_hc3  = pd.read_csv("human_arm/results/final_audited/human_3cohort_hc3_meta_locked.csv")
df_pw   = pd.read_csv("human_arm/results/final_audited/human_3cohort_ano6_pathway_module_meta.csv")
df_bulk = pd.read_csv("human_arm/results/bulk_meta/human_5cohort_nonoverlapping_bulk_meta.csv")

# ==============================================================================
# FIGURE H1: ZYMOGEN-COMPOSITIONAL BENCHMARK & TWO-PART HURDLE RECRUITMENT (18 DONORS)
# ==============================================================================
fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.4, 5.3), gridspec_kw={"width_ratios": [1.45, 1.0]})

order_g = ["ANO6", "PRKCA", "CAMK2D", "MAPK1", "EGR1", "SOX9", "PPIA", "GAPDH", "ACTB", "RPL13A"]
sub_n = df_norm.set_index("Gene").loc[order_g].reset_index()
y = np.arange(len(order_g))
h = 0.26

axA.axvline(0, color="#333333", lw=0.9, ls="--", zorder=1)
axA.barh(y + h, sub_n["UMI_Cell_HL"], height=h, color=STEEL, alpha=0.88, label="Raw UMI / cell")
axA.barh(y,     sub_n["NonZym_HL"],   height=h, color=TEAL,  alpha=0.88, label="Non-Zymogen CPM")
axA.barh(y - h, sub_n["TMM_HL"],      height=h, color=BRICK, alpha=0.88, label="TMM Pseudobulk")

axA.set_yticks(y)
axA.set_yticklabels([f"{g}\n(TMM {p})" for g, p in zip(sub_n["Gene"], sub_n["TMM_pos"])], fontsize=8.2)
axA.invert_yaxis()
axA.set_xlim(-1.35, 7.25)
axA.axhline(5.5, color="#888888", lw=0.75, ls=":")
# Placed cleanly in open whitespace (zero bar overlap)
axA.text(7.05, 0.15, "Target / Kinases / ADM", fontsize=7.8, color="#444444", ha="right", va="center", style="italic")
axA.text(7.05, 5.85, "Housekeeping Benchmarks", fontsize=7.8, color="#444444", ha="right", va="center", style="italic")
axA.set_xlabel("Hodges–Lehmann Paired Δ log₂ (High-ADM D8–D9 vs. Mature D0–D1, n = 18 donors)")
axA.set_title("A. Zymogen-Compositional Audit Across 3 Human Cohorts", loc="left", pad=8)
axA.legend(frameon=False, loc="lower right", fontsize=8.2)

genes_b = ["ANO6", "PRKCA", "CAMK2D", "EGR1"]
sub_h = df_hurd.set_index("Gene").loc[genes_b].reset_index()
x = np.arange(len(genes_b))
w = 0.34
axB.bar(x - w/2, sub_h["Med_Det_D01"], width=w, color=SLATE, alpha=0.85, label="Mature Acinar (D0–D1)")
axB.bar(x + w/2, sub_h["Med_Det_D89"], width=w, color=BRICK, alpha=0.90, label="High-ADM Acinar (D8–D9)")

for i, row in sub_h.iterrows():
    top = max(row["Med_Det_D01"], row["Med_Det_D89"]) + 2.2
    p_str = f"P = {row['P_Det']:.1e}" if row["P_Det"] < 0.001 else f"P = {row['P_Det']:.4f}"
    axB.text(i, top, f"+{row['HL_Delta_Det_pp']:.1f} pp\n{p_str}\n({row['Pos_Det']})",
             ha="center", va="bottom", fontsize=7.6, color="#111111")

axB.set_xticks(x)
axB.set_xticklabels([f"{g}\n(n=18)" for g in genes_b], fontsize=8.5)
axB.set_ylim(0, 88)
axB.set_ylabel("Median Expressing Acinar Cells (%)")
axB.set_title("B. Hurdle Recruitment (D0–D1 → D8–D9)", loc="left", pad=8)
axB.legend(frameon=False, loc="upper left", fontsize=8.2)

plt.tight_layout(w_pad=2.2)
fig.savefig(os.path.join(FIG_DIR, "FigH1_Zymogen_Audit_and_Hurdle_18Donors.png"), dpi=600, bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, "FigH1_Zymogen_Audit_and_Hurdle_18Donors.pdf"), bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# FIGURE H2: WITHIN-DONOR TME COMPARTMENT CONTRASTS & 5-COHORT BULK FOREST PLOT
# ==============================================================================
fig, (axA, axB) = plt.subplots(1, 2, figsize=(12.6, 4.9), gridspec_kw={"width_ratios": [1.0, 1.2]})

tme_data = pd.DataFrame([
    {"Comp": "Fibroblast / CAF (n=9)",  "HL":  0.445, "lo":  0.11, "hi":  1.40, "fdr": 0.148},
    {"Comp": "Myeloid (n=10)",          "HL": -0.102, "lo": -0.49, "hi":  0.60, "fdr": 0.750},
    {"Comp": "Endothelial (n=10)",      "HL": -0.105, "lo": -0.56, "hi":  0.42, "fdr": 0.846},
    {"Comp": "Ductal Epithelial (n=10)","HL": -0.437, "lo": -0.69, "hi":  0.19, "fdr": 0.413},
    {"Comp": "ADM Acinar (n=10)",       "HL": -0.437, "lo": -0.66, "hi": -0.03, "fdr": 0.111},
    {"Comp": "Lymphoid (n=8)",          "HL": -1.064, "lo": -1.60, "hi": -0.46, "fdr": 0.047},
])
yt = np.arange(len(tme_data))
axA.axvline(0, color="#333333", lw=0.9, ls="--")
for i, r in tme_data.iterrows():
    col = BRICK if r["fdr"] < 0.05 else (TEAL if r["HL"] > 0 else STEEL)
    axA.errorbar(r["HL"], i, xerr=[[r["HL"] - r["lo"]], [r["hi"] - r["HL"]]],
                 fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3.5, markersize=6.5)
    axA.text(1.52, i, f"q = {r['fdr']:.3f}", va="center", ha="left", fontsize=8.0,
             fontweight="bold" if r["fdr"] < 0.05 else "normal", color=col)
axA.set_yticks(yt)
axA.set_yticklabels(tme_data["Comp"])
axA.invert_yaxis()
axA.set_xlim(-1.85, 2.20)
axA.set_xlabel("Within-Donor Δ log₂(TMM CPM) vs. Mature Acinar (HL ± 95% CI)")
axA.set_title("A. Pancreatic TME Compartment ANO6 Expression", loc="left", pad=8)

g_col = next(c for c in df_bulk.columns if "hedges" in c.lower() or c == "Hedges_g")
nc_col = next(c for c in df_bulk.columns if "ctrl" in c.lower() and "n_" in c.lower())
np_col = next(c for c in df_bulk.columns if "pdac" in c.lower() and "n_" in c.lower())
gse_col = next(c for c in df_bulk.columns if "gse" in c.lower())

b_rows = []
for _, r in df_bulk.iterrows():
    if "pooled" in str(r[gse_col]).lower() or "meta" in str(r[gse_col]).lower():
        continue
    g = float(r[g_col]); nc = float(r[nc_col]); npd = float(r[np_col])
    se = np.sqrt((nc + npd) / (nc * npd) + (g ** 2) / (2.0 * (nc + npd)))
    b_rows.append({"Label": f"{r[gse_col]} ({int(nc)} vs {int(npd)})", "g": g, "lo": g - 1.96*se, "hi": g + 1.96*se, "is_meta": False})
b_rows.append({"Label": "Pooled RE (N=303, I²=0.0%)", "g": 0.212, "lo": -0.015, "hi": 0.439, "is_meta": True})
df_bp = pd.DataFrame(b_rows)

yb = np.arange(len(df_bp))
axB.axvline(0, color="#333333", lw=0.9, ls="--")
for i, r in df_bp.iterrows():
    if r["is_meta"]:
        axB.axhline(i - 0.5, color="#888888", lw=0.7, ls=":")
        axB.errorbar(r["g"], i, xerr=[[r["g"] - r["lo"]], [r["hi"] - r["g"]]],
                     fmt="D", color=BRICK, ecolor=BRICK, elinewidth=2.0, capsize=4, markersize=7.5)
        axB.text(1.22, i, f"g = {r['g']:+.3f}\n(P = 0.068)", va="center", ha="left", fontsize=8.0, fontweight="bold", color=BRICK)
    else:
        axB.errorbar(r["g"], i, xerr=[[r["g"] - r["lo"]], [r["hi"] - r["g"]]],
                     fmt="s", color=STEEL, ecolor=STEEL, elinewidth=1.4, capsize=3, markersize=6)
        axB.text(1.22, i, f"g = {r['g']:+.3f}", va="center", ha="left", fontsize=8.0, color="#222222")

axB.set_yticks(yb)
axB.set_yticklabels(df_bp["Label"])
axB.invert_yaxis()
axB.set_xlim(-1.15, 1.88)
axB.set_xlabel("Hedges' g (PDAC vs. Control Bulk Pancreas, ± 95% CI)")
axB.set_title("B. 5-Cohort Bulk Meta-Analysis (Composition Masking)", loc="left", pad=8)

plt.tight_layout(w_pad=2.2)
fig.savefig(os.path.join(FIG_DIR, "FigH2_TME_Contrasts_and_Bulk_Masking.png"), dpi=600, bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, "FigH2_TME_Contrasts_and_Bulk_Masking.pdf"), bbox_inches="tight")
plt.close(fig)

# ==============================================================================
# FIGURE H3: 3-COHORT HC3 CIRCUIT, ANO6+ PATHWAY MODULES & ALPHAFOLD V6 REWIRING
# ==============================================================================
fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(15.0, 5.0), gridspec_kw={"width_ratios": [1.05, 1.18, 0.95]})

sig_patches = [
    mpatches.Patch(color=BRICK, label="FDR q < 0.05"),
    mpatches.Patch(color=AMBER, label="Nominal P < 0.05"),
    mpatches.Patch(color=SLATE, label="Not significant"),
]

hc3_order = ["ADM_nz -> ANO6_nz", "ANO6_nz -> EGR1_nz", "ANO6_nz -> SOX9_nz",
             "CAMK2D_nz -> ANO6_nz", "MAPK1_nz -> ANO6_nz", "ANO6_nz -> KRT19_nz", "ANO6_nz -> KRT8_nz"]
sub_hc = df_hc3.set_index("Edge").loc[hc3_order].reset_index()
yh = np.arange(len(sub_hc))
axA.axvline(0, color="#333333", lw=0.9, ls="--")
for i, r in sub_hc.iterrows():
    col = BRICK if r["FDR_BH"] < 0.05 else (AMBER if r["P_raw"] < 0.05 else SLATE)
    axA.errorbar(r["Meta_B"], i, xerr=1.96*r["Meta_SE"], fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3.2, markersize=6)
    tag = f"q={r['FDR_BH']:.3f}" if r["FDR_BH"] < 0.05 else f"P={r['P_raw']:.3f}"
    axA.text(0.178, i, tag, va="center", ha="left", fontsize=7.6, color=col, fontweight="bold" if r["P_raw"] < 0.05 else "normal")
axA.set_yticks(yh)
axA.set_yticklabels([e.replace("_nz", "").replace("->", "→") for e in sub_hc["Edge"]], fontsize=8.3)
axA.invert_yaxis()
axA.set_xlim(-0.07, 0.265)
axA.set_xlabel("Random-Effects Meta β (± 95% CI)")
axA.set_title("A. Zymogen+Prolif+UPR HC3 Circuit\n(20,667 cells, 3 cohorts)", loc="left", pad=8)
axB.legend(handles=sig_patches, frameon=False, loc="lower right", fontsize=7.8)

pw_labels = {
    "NFkB_Inflammation": "NF-κB Inflammation",
    "Secretory_Zymogen_Core": "Secretory Zymogen Core",
    "AP1_ImmediateEarly_Stress": "AP-1 / Immediate-Early Stress",
    "Membrane_Lipid_Remodeling": "Membrane Lipid Remodeling",
    "Regulated_Cell_Death": "Regulated Cell Death",
    "Ca2_PKC_CaMKII_Signaling": "Ca²⁺ / PKC / CaMKII Signaling",
    "ADM_Ductal_Plasticity": "ADM / Ductal Plasticity",
    "ER_Stress_UPR": "ER Stress / UPR",
}
sub_pw = df_pw.copy().reset_index(drop=True)
yp = np.arange(len(sub_pw))
axB.axvline(0, color="#333333", lw=0.9, ls="--")
for i, r in sub_pw.iterrows():
    col = BRICK if r["FDR_BH"] < 0.05 else (AMBER if r["P_raw"] < 0.05 else SLATE)
    axB.barh(i, r["Z"], height=0.62, color=col, alpha=0.88)
    lbl = f"Z={r['Z']:.2f}, q={r['FDR_BH']:.1e}" if r["FDR_BH"] < 0.01 else f"Z={r['Z']:.2f}, P={r['P_raw']:.3f}"
    axB.text(max(r["Z"], 0) + 0.18, i, lbl, va="center", ha="left", fontsize=7.5, color="#111111")
axB.set_yticks(yp)
axB.set_yticklabels([pw_labels.get(p, p.replace("_", " ")) for p in sub_pw["Pathway_Module"]], fontsize=8.1)
axB.invert_yaxis()
axB.set_xlim(-0.5, 11.4)
axB.set_xlabel("3-Cohort Random-Effects Meta Z-Score")
axB.set_title("B. ANO6+ vs. ANO6− Acinar Pathways\n(Zymogen+UMI+Donor Adjusted)", loc="left", pad=8)

sites = ["Mouse\nSer-157\n(MAPK/ERK)", "Human\nSer-155\n(CaMKII/PKA)", "Human\nSer-156\n(PKA/PKC)", "Human\nThr-47\n(Buried [S/T]P)"]
d_scrd = [34.53, 37.91, 36.75, 32.45]
d_ca2  = [29.64, 30.26, 29.21, 34.15]
xs = np.arange(len(sites))
w = 0.35
axC.bar(xs - w/2, d_scrd, width=w, color=STEEL, alpha=0.9, label="Min Cα → SCRD (525–559)")
axC.bar(xs + w/2, d_ca2,  width=w, color=TEAL,  alpha=0.9, label="Min Cα → Ca²⁺-Binding Site")
for i in range(len(sites)):
    axC.text(i - w/2, d_scrd[i] + 0.7, f"{d_scrd[i]:.1f}", ha="center", va="bottom", fontsize=7.2)
    axC.text(i + w/2, d_ca2[i] + 0.7,  f"{d_ca2[i]:.1f}", ha="center", va="bottom", fontsize=7.2)
axC.set_xticks(xs)
axC.set_xticklabels(sites, fontsize=7.6)
axC.set_ylim(0, 49)
axC.set_ylabel("3D Cα Distance in AlphaFold v6 (Å)")
axC.set_title("C. Dual-Species Loop Geometry\n(Conserved Distance, Rewired Kinase)", loc="left", pad=8)
axC.legend(frameon=False, loc="upper right", fontsize=7.6)

plt.tight_layout(w_pad=2.1)
fig.savefig(os.path.join(FIG_DIR, "FigH3_Circuit_Pathways_and_Structural_Rewiring.png"), dpi=600, bbox_inches="tight")
fig.savefig(os.path.join(FIG_DIR, "FigH3_Circuit_Pathways_and_Structural_Rewiring.pdf"), bbox_inches="tight")
plt.close(fig)

print("Re-generated clean 600-DPI figures (PNG + PDF) with all 4 visual defects fixed.")
