# stage1_2_master_fix.R
suppressMessages(library(Seurat))
suppressMessages(library(celda))
suppressMessages(library(edgeR))
suppressMessages(library(limma))
suppressMessages(library(DESeq2))
suppressMessages(library(Matrix))

cat("=== 1. LOADING SEURAT OBJECT & HARMONIZING LINEAGE LABELS ===\n")
seurat_obj <- readRDS("Pancreas_WT_CER_Final.rds")
raw_clust <- as.character(seurat_obj$annotated_clusters)

# Harmonize fragmented WT/CER cluster names into 8 clean biological lineages
clean_lineage <- ifelse(raw_clust == "Acinar", "Acinar",
                 ifelse(raw_clust == "Ductal", "Ductal",
                 ifelse(grepl("^Macrophages", raw_clust), "Macrophage",
                 ifelse(grepl("Stellate", raw_clust), "Stellate",
                 ifelse(grepl("^Endothelial", raw_clust), "Endothelial",
                 ifelse(raw_clust %in% c("B_lymphocytes", "NKs_Tcells", "Lymph_nodes"), "Lymphoid",
                 ifelse(grepl("^Endocrine", raw_clust), "Endocrine", "Other_Stromal")))))))

seurat_obj$Clean_Lineage <- clean_lineage

# Also track Stellate sub-state (Quiescent vs Activated)
stellate_state <- ifelse(grepl("^Quiescent_Pancreatic_Stellate", raw_clust), "Quiescent_Stellate",
                  ifelse(grepl("^Activated_Pancreatic_Stellate", raw_clust), "Activated_Stellate", clean_lineage))
seurat_obj$Stellate_State <- stellate_state

# Define 5 Broad Parent Classes for DecontX 'z'
# Grouping Acinar + Ductal into 'Epithelial' protects ADM markers (Krt8/18/19) from cross-subtraction
# while isolating 'Myeloid' forces DecontX to strip macrophage soup (Lyz2/Cd68) from Epithelial & Stromal cells!
parent_z <- ifelse(clean_lineage %in% c("Acinar", "Ductal", "Endocrine"), "Epithelial",
            ifelse(clean_lineage == "Macrophage", "Myeloid",
            ifelse(clean_lineage %in% c("Stellate", "Other_Stromal"), "Stromal",
            ifelse(clean_lineage == "Endothelial", "Endothelial", "Lymphoid"))))
seurat_obj$Parent_Class <- parent_z

cat("\n--- Corrected Cell Composition Table (WT vs CER) ---\n")
comp_tab <- table(seurat_obj$Clean_Lineage, seurat_obj$orig.ident)
comp_pct <- prop.table(comp_tab, margin = 2) * 100
print(cbind(WT_Cells = comp_tab[, "WT"], WT_Pct = round(comp_pct[, "WT"], 2),
            CER_Cells = comp_tab[, "CER"], CER_Pct = round(comp_pct[, "CER"], 2),
            Shift_Pct = round(comp_pct[, "CER"] - comp_pct[, "WT"], 2)))

cat("\n--- Stellate State Transition Breakdown (WT vs CER) ---\n")
print(table(seurat_obj$Stellate_State[seurat_obj$Clean_Lineage == "Stellate"],
            seurat_obj$orig.ident[seurat_obj$Clean_Lineage == "Stellate"]))

cat("\n=== 2. RUNNING LINEAGE-GUIDED DECONTX ===\n")
raw_counts <- GetAssayData(seurat_obj, assay = "RNA", layer = "counts")

# Pass z = Parent_Class and batch = Sample for accurate myeloid soup subtraction
decontX_res <- decontX(
  x = raw_counts,
  z = seurat_obj$Parent_Class,
  batch = seurat_obj$Sample,
  maxIter = 500
)

# Round decontaminated counts to nearest integer for discrete Negative Binomial GLMs & exact detection %
clean_counts <- round(decontX_res$decontXcounts)
seurat_obj[["DecontX"]] <- CreateAssayObject(counts = clean_counts)
seurat_obj$Contamination_Fraction <- decontX_res$contamination

cat("\nMean Contamination Fraction per Sample (Lineage-Guided):\n")
print(tapply(seurat_obj$Contamination_Fraction, seurat_obj$Sample, mean))

cat("\n=== 3. PRE vs POST DECONTX BENCHMARK (INTEGER-ROUNDED) ===\n")
benchmark_lineages <- c("Acinar", "Stellate", "Ductal", "Macrophage", "Endothelial")
bench_rows <- list()

for (lin in benchmark_lineages) {
  for (cond in c("WT", "CER")) {
    idx <- which(seurat_obj$Clean_Lineage == lin & seurat_obj$orig.ident == cond)
    if (length(idx) == 0) next
    
    raw_ano6_sum <- sum(raw_counts["Ano6", idx])
    raw_ano6_det <- mean(raw_counts["Ano6", idx] > 0) * 100
    raw_lyz2_det <- mean(raw_counts["Lyz2", idx] > 0) * 100
    
    cln_ano6_sum <- sum(clean_counts["Ano6", idx])
    cln_ano6_det <- mean(clean_counts["Ano6", idx] > 0) * 100
    cln_lyz2_det <- mean(clean_counts["Lyz2", idx] > 0) * 100
    
    bench_rows[[paste(lin, cond)]] <- data.frame(
      Lineage = lin, Condition = cond, Cells = length(idx),
      Raw_Ano6 = raw_ano6_sum, Clean_Ano6 = cln_ano6_sum,
      Raw_Ano6_Det = round(raw_ano6_det, 2), Clean_Ano6_Det = round(cln_ano6_det, 2),
      Raw_Lyz2_Det = round(raw_lyz2_det, 2), Clean_Lyz2_Det = round(cln_lyz2_det, 2)
    )
  }
}
df_bench <- do.call(rbind, bench_rows)
print(df_bench, row.names = FALSE)

saveRDS(seurat_obj, "pancreas_decontx_lineage_clean.rds")

cat("\n=== 4. STAGE 2: TRIANGULATED PSEUDOBULK DE (edgeR + limma-voom + DESeq2) ===\n")
target_genes <- c("Ano6", "Krt8", "Krt18", "Krt19", "Reg3g", "Col1a1", "Spp1", "Lgals1")

for (lin in c("Acinar", "Stellate", "Ductal", "Macrophage")) {
  cat(sprintf("\n------------------------------------------------------------\n"))
  cat(sprintf("LINEAGE: %s (Sample-Level Pseudobulk: WT_36, WT_88 vs CER_89, CER_90)\n", lin))
  cat(sprintf("------------------------------------------------------------\n"))
  
  idx <- which(seurat_obj$Clean_Lineage == lin)
  sub_counts <- clean_counts[, idx]
  sub_meta <- seurat_obj@meta.data[idx, ]
  
  samples <- c("WT_36", "WT_88", "CER_89", "CER_90")
  pb_mat <- matrix(0, nrow = nrow(sub_counts), ncol = length(samples),
                   dimnames = list(rownames(sub_counts), samples))
  
  sample_summary <- data.frame()
  for (s in samples) {
    s_idx <- which(sub_meta$Sample == s)
    if (length(s_idx) > 0) {
      pb_mat[, s] <- rowSums(sub_counts[, s_idx, drop = FALSE])
      ano6_det_s <- mean(sub_counts["Ano6", s_idx] > 0) * 100
      sample_summary <- rbind(sample_summary, data.frame(
        Sample = s, Cells = length(s_idx),
        Ano6_Clean_Counts = pb_mat["Ano6", s],
        Ano6_Det_Pct = round(ano6_det_s, 2)
      ))
    }
  }
  cat("Per-Sample Replicate Breakdown:\n")
  print(sample_summary, row.names = FALSE)
  
  # Explicitly set WT as reference level so positive logFC = Higher in CER!
  group <- factor(c("WT", "WT", "CER", "CER"), levels = c("WT", "CER"))
  design <- model.matrix(~group)
  
  # 1. edgeR Quasi-Likelihood (Robust)
  y <- DGEList(counts = pb_mat, group = group)
  keep <- filterByExpr(y, group = group, min.count = 3, min.total.count = 10)
  keep["Ano6"] <- TRUE # Ensure Ano6 is always evaluated even in low-expression lineages
  y <- y[keep, , keep.lib.sizes = FALSE]
  y <- calcNormFactors(y, method = "TMM")
  y <- estimateDisp(y, design, robust = TRUE)
  fit_edger <- glmQLFit(y, design, robust = TRUE)
  qlf <- glmQLFTest(fit_edger, coef = 2)
  res_edger <- topTags(qlf, n = Inf)$table
  
  # 2. limma-voom
  v <- voom(y, design, plot = FALSE)
  fit_voom <- lmFit(v, design)
  fit_voom <- eBayes(fit_voom, robust = TRUE)
  res_voom <- topTable(fit_voom, coef = 2, number = Inf)
  
  # 3. DESeq2
  col_data <- data.frame(group = group, row.names = samples)
  dds <- suppressMessages(DESeqDataSetFromMatrix(countData = pb_mat[keep, ], colData = col_data, design = ~group))
  dds <- suppressMessages(DESeq(dds, quiet = TRUE))
  res_deseq <- as.data.frame(results(dds, contrast = c("group", "CER", "WT")))
  
  # Combine triangulated results for key genes
  present_targets <- intersect(target_genes, rownames(res_edger))
  tri_table <- data.frame(
    Gene = present_targets,
    edgeR_logFC = round(res_edger[present_targets, "logFC"], 3),
    edgeR_P = signif(res_edger[present_targets, "PValue"], 3),
    edgeR_FDR = signif(res_edger[present_targets, "FDR"], 3),
    voom_logFC = round(res_voom[present_targets, "logFC"], 3),
    voom_FDR = signif(res_voom[present_targets, "adj.P.Val"], 3),
    DESeq2_logFC = round(res_deseq[present_targets, "log2FoldChange"], 3),
    DESeq2_FDR = signif(res_deseq[present_targets, "padj"], 3)
  )
  cat("\nTriangulated Differential Expression (CER vs WT):\n")
  print(tri_table, row.names = FALSE)
}