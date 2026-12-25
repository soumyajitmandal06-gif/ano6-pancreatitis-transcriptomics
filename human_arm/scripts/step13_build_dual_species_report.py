import os
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

def set_row_cant_split(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:cantSplit"))

def set_row_header(row):
    trPr = row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))

doc = Document()

# Page margins & base typography
for sec in doc.sections:
    sec.top_margin = Inches(0.85)
    sec.bottom_margin = Inches(0.85)
    sec.left_margin = Inches(0.85)
    sec.right_margin = Inches(0.85)

normal = doc.styles["Normal"]
normal.font.name = "Calibri"
normal.font.size = Pt(11)
normal.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.15

def add_h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(14)
    r.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)
    return p

def add_h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11.5)
    r.font.color.rgb = RGBColor(0x2B, 0x5C, 0x8F)
    return p

def add_bullet(lead, body):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    r1 = p.add_run(lead)
    r1.bold = True
    p.add_run(body)

def add_table(headers, rows, col_widths=None):
    t = doc.add_table(rows=1 + len(rows), cols=len(headers))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.style = "Light Grid Accent 1"
    t.autofit = False
    set_row_header(t.rows[0])
    set_row_cant_split(t.rows[0])
    for j, h in enumerate(headers):
        cell = t.rows[0].cells[j]
        if col_widths:
            cell.width = Inches(col_widths[j])
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(h))
        r.bold = True
        r.font.size = Pt(9.2)
    for i, row in enumerate(rows):
        set_row_cant_split(t.rows[i + 1])
        for j, val in enumerate(row):
            cell = t.rows[i + 1].cells[j]
            if col_widths:
                cell.width = Inches(col_widths[j])
            cell.text = ""
            r = cell.paragraphs[0].add_run(str(val))
            r.font.size = Pt(9.2)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)

def add_fig(path, caption, width=6.6):
    if os.path.exists(path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.add_run().add_picture(path, width=Inches(width))
        cp = doc.add_paragraph()
        cp.alignment = WD_ALIGN_PARAGRAPH.LEFT
        cp.paragraph_format.space_after = Pt(8)
        cp.paragraph_format.keep_together = True
        r = cp.add_run(caption)
        r.italic = True
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0x44, 0x44, 0x44)

# Title Block
tp = doc.add_paragraph()
tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
tr = tp.add_run("Dual-Species Translation of ANO6 (TMEM16F) in Pancreatic Acinar Injury and Acinar-to-Ductal Metaplasia")
tr.bold = True
tr.font.size = Pt(16)
tr.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D)

sp = doc.add_paragraph()
sp.alignment = WD_ALIGN_PARAGRAPH.CENTER
sr = sp.add_run("Forensically Audited Multi-Cohort Human scRNA-seq (20,667 Verified Acinar Cells, 18 Donors), 5-Cohort Bulk Meta-Analysis (N = 306), and AlphaFold v6 Structural Rewiring Report")
sr.italic = True
sr.font.size = Pt(10.5)
sr.font.color.rgb = RGBColor(0x55, 0x55, 0x55)

# 1. Executive Summary
add_h1("1. Executive Summary")
doc.add_paragraph(
    "This report integrates the audited murine acute pancreatitis arm (GSE188819; 32,830 cells) with a forensically verified human translational arm spanning three independent human pancreas single-cell RNA-seq cohorts (GSE212966, GSE229413, GSE155698; 20,667 immune- and stroma-free verified acinar cells across 18 donors), five non-overlapping human bulk pancreas cohorts (N = 306 total; 303 control vs. PDAC + 3 chronic pancreatitis), and AlphaFold v6 3D structural comparisons of mouse (Q6P9J9) and human (Q4KMQ2) ANO6."
)
doc.add_paragraph(
    "A central methodological discovery of this audit is that pancreatic digestive zymogens constitute 66.6% of mature acinar UMIs and collapse to 46.6% during acinar-to-ductal metaplasia (ADM) and 0.7% in ductal epithelium. Naive raw CPM therefore inflates apparent human ANO6 induction (2.43×–5.26×). Separating absolute transcript abundance, non-zymogen transcriptome share, and TMM-normalized pseudobulk resolves every cross-cohort discrepancy and reveals an evolutionarily shifted regulatory architecture:"
)
add_bullet("Murine Acute Pancreatitis (Transcriptional + PTM Synergy): ", "Caerulein injury selectively induces murine Ano6 above the TMM baseline (edgeR QLF log2FC = +0.968, P = 0.0454; UMI-adjusted OR = 2.12×, P = 0.0148) alongside an accessible N-terminal MAPK/ERK motif (Ser-157, KTRSPFG), producing 17.9-fold dual mRNA + PTM scramblase flux synergy in steady-state 48 h RK45 ODE modeling (24-regime sweep: 5.10×–20.17×, median 15.68×).")
add_bullet("Human Pancreas ADM (Hurdle Recruitment + Rewired Kinase Gating): ", "Across 18 human donors, ANO6 doubles in expressing-cell recruitment (14.1% → 27.8%, Hodges–Lehmann +12.42 pp, LODO [+10.41, +13.08], 15/18 positive, P = 5.03 × 10⁻⁴) and rises 2.13× in raw UMI/cell (+1.091 log2, P = 0.0312), while remaining constitutively maintained relative to the expanding non-zymogen transcriptome (Non-Zymogen CPM +0.223 log2, P = 0.113; TMM −0.393 log2, P = 0.068; calibrated against housekeeping PPIA +0.070 log2, P = 0.70). In contrast, the human kinases matching ANO6's rewired Ser-155/156 loop surge strongly even above strict TMM: PRKCA (+1.495 log2, 2.82×, 13/18, P = 0.00123; detection 1.3% → 14.5%) and CAMK2D (+0.374 log2, 1.30×, 13/18, P = 0.00152; detection 4.0% → 22.8%), whereas mouse-pathway MAPK1 drops (−0.390 log2, P = 0.0084).")
add_bullet("Conserved Inflammatory & Early-Stress Circuit: ", "After explicit adjustment for zymogen fraction, non-zymogen UMI depth, mitochondrial %, proliferation, ER stress/UPR, and donor fixed effects across all 20,667 cells, ADM → ANO6 replicates with zero heterogeneity (Meta β = +0.0290, Z = 3.51, FDR = 0.0044, I² = 0.0%), ANO6 → EGR1 remains positive (Meta β = +0.0863, P = 0.0265), and NF-κB Inflammation emerges as the #1 pathway enriched in ANO6+ human acinar cells across all three cohorts (Meta Z = 7.12, FDR = 8.55 × 10⁻¹², I² = 0.0%).")
add_bullet("Bulk Tissue Composition Masking: ", "Within-donor pancreatic TME profiling (n = 8–10 donors) shows broad ANO6 expression in Fibroblasts/CAFs (+0.445 log2 vs. Mature Acinar), Myeloid (−0.102), and Endothelial (−0.105) cells, with only Lymphoid significantly lower (−1.064 log2, q = 0.047). This directly explains why 5-cohort bulk pancreas meta-analysis (N = 303 Ctrl/PDAC, I² = 0.0%) yields only a modest pooled Hedges' g = +0.212 (95% CI [−0.015, +0.439], P = 0.068).")

# 2. Cohort Inventory & Forensic QC Patches
add_h1("2. Human Cohort Inventory & Forensic QC Audits")
add_table(
    ["Cohort", "Tissue / Processing", "Verified Acinar Cells", "Donors", "Key Forensic Audit / Patch Applied"],
    [
        ["GSE212966", "Tumor-adjacent pancreas (Wang et al.)", "2,890", "4", "Patched 3 misclassified immune clusters (7, 11, 19) out of Acinar label into gse212966_verified_clean.h5ad."],
        ["GSE229413", "Healthy Gift-of-Life donors (Carpenter et al., SoupX)", "15,202", "6", "Used author-run SoupX ambient-corrected matrix; fixed space-delimited R metadata & Unicode filename."],
        ["GSE155698", "Whole pancreas: 5 PDAC + 3 AdjNorm (Steele et al.)", "2,575", "8", "Excluded PBMC samples; verified 57.4%–79.3% zymogen fraction & 0.0 median KRT19 across all 8 donors."],
        ["5 Bulk GEO Cohorts", "GSE15471, GSE62452, GSE71989, GSE91035, GSE143754", "N = 306 bulk", "306", "Removed duplicate GSE28735 (subset of GSE62452); accounted for 100% of samples (303 Ctrl/PDAC + 3 CP)."],
    ],
    col_widths=[1.05, 1.45, 0.95, 0.55, 2.80]
)

# 3. Zymogen-Compositional Audit & Hurdle Recruitment
add_h1("3. Zymogen-Compositional Benchmark & Hurdle Recruitment (18 Donors)")
add_table(
    ["Gene / Role", "UMI/Cell HL log2 (pos)", "NonZym CPM HL log2 (P)", "TMM HL log2 (pos, P)", "Detection D0–D1 → D8–D9 (P)"],
    [
        ["ANO6 (Target)", "+1.091 (15/18)", "+0.223 (0.113)", "−0.393 (4/18, 0.068)", "14.1% → 27.8% (5.03e-4)"],
        ["PRKCA (Ser-156 Kinase)", "+3.115 (14/18)", "+1.982 (0.0015)", "+1.495 (13/18, 0.0012)", "1.3% → 14.5% (1.23e-3)"],
        ["CAMK2D (Ser-155 Kinase)", "+1.766 (14/18)", "+1.008 (0.0010)", "+0.374 (13/18, 0.0015)", "4.0% → 22.8% (1.47e-3)"],
        ["MAPK1 (Mouse Kinase)", "+0.907 (12/18)", "+0.090 (0.234)", "−0.390 (2/18, 0.0084)", "—"],
        ["EGR1 (Early Stress TF)", "+4.766 (18/18)", "+3.613 (8.0e-6)", "+3.027 (18/18, 8.0e-6)", "12.2% → 71.6% (7.6e-6)"],
        ["SOX9 (ADM TF)", "+6.781 (16/18)", "+5.267 (4.4e-4)", "+4.187 (16/18, 4.4e-4)", "—"],
        ["PPIA (HK Control)", "+1.467 (18/18)", "+0.569 (8.0e-6)", "+0.070 (8/18, 0.702)", "Calibration anchor"],
        ["RPL13A (Ribosomal HK)", "+0.158 (10/18)", "−0.472 (0.0016)", "−0.980 (1/18, 8.4e-4)", "Secretory shutdown"],
    ],
    col_widths=[1.45, 1.15, 1.25, 1.40, 1.55]
)
add_fig("human_arm/figures/FigH1_Zymogen_Audit_and_Hurdle_18Donors.png",
        "Figure H1. (A) Paired Hodges–Lehmann Δ log2 across Raw UMI/cell, Non-Zymogen CPM, and TMM pseudobulk (High-ADM D8–D9 vs. Mature D0–D1, n = 18 donors across 3 human cohorts), benchmarked against housekeeping controls (PPIA = +0.070 under TMM). (B) Two-part hurdle recruitment confirming doubled ANO6 detection (+12.4 pp, P = 5.0 × 10⁻⁴) alongside 5.7×–11.2× recruitment of its rewired human kinases CAMK2D and PRKCA.")

# 4. TME Contrasts & Bulk Masking
add_h1("4. Within-Donor TME Compartment Contrasts & 5-Cohort Bulk Meta-Analysis")
add_fig("human_arm/figures/FigH2_TME_Contrasts_and_Bulk_Masking.png",
        "Figure H2. (A) Within-donor Δ log2(TMM CPM) across pancreatic TME compartments relative to Mature Acinar (GSE212966 + GSE229413, n = 8–10 matched donors). Broad stromal/myeloid/endothelial ANO6 expression contrasts with significant depletion only in Lymphoid cells (q = 0.047). (B) DerSimonian–Laird random-effects meta-analysis across 5 non-overlapping bulk pancreas cohorts (N = 303 Ctrl vs. PDAC, I² = 0.0%, pooled Hedges' g = +0.212, P = 0.068), demonstrating cellular-composition masking in bulk homogenates.")

# 5. Circuit, Pathways & AlphaFold v6 Rewiring
add_h1("5. Confounder-Adjusted Circuit, ANO6+ Pathways & AlphaFold v6 Rewiring")
add_fig("human_arm/figures/FigH3_Circuit_Pathways_and_Structural_Rewiring.png",
        "Figure H3. (A) 3-cohort random-effects HC3 meta-analysis (20,667 verified acinar cells) adjusted for non-zymogen UMI depth, zymogen fraction, MT%, proliferation, ER stress/UPR, and donor fixed effects: ADM → ANO6 replicates with zero heterogeneity (q = 0.004, I² = 0.0%), while late ductal keratins (KRT19/KRT8) are null. (B) ANO6+ vs. ANO6− pathway module meta-analysis highlighting NF-κB Inflammation (Z = 7.12, q = 8.5 × 10⁻¹², I² = 0.0%). (C) AlphaFold v6 3D Cα distances showing conserved N-terminal loop geometry (~29–30 Å to Ca²⁺-binding site; ~35–38 Å to SCRD 525–559) despite kinase-motif rewiring from mouse MAPK/ERK (Ser-157) to human CaMKII/PKA/PKC (Ser-155/Ser-156).")

# 6. Continuous ADM Wave & Dual-Species Synthesis
add_h1("6. Continuous 10-Decile ADM Wave & Dual-Species Synthesis")
add_fig("human_arm/figures/FigH4_WithinDonor_Decile_Trajectories_and_DualSpecies_Synthesis.png",
        "Figure H4. (A) Cubic UMI-residualized within-donor 10-decile trajectories (D0 → D9) in active tumor-adjacent ADM (GSE212966, n = 4) and healthy organ donors (GSE229413, n = 6), illustrating late-ADM kinase amplification (PRKCA, CAMK2D) above ANO6. (B) Direct dual-species comparison under TMM normalization contrasting mouse transcriptional Ano6 induction (+0.97 log2, P = 0.045) with human rewired kinase gating (PRKCA +1.50 log2, CAMK2D +0.37 log2 vs. human ANO6 −0.39 log2 and MAPK1 −0.39 log2).")

out_path = "human_arm/report/ANO6_Dual_Species_Human_Translation_Final_Report.docx"
doc.save(out_path)
print(f"Saved report: {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")
