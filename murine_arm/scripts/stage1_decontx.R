# stage1_decontx.R
suppressMessages(library(Seurat))
suppressMessages(library(celda))
suppressMessages(library(ggplot2))
suppressMessages(library(Matrix))

cat("=== 1. LOADING SEURAT OBJECT ===\n")
# Loading the primary unfiltered RDS file
seurat_obj <- readRDS("Pancreas_WT_CER_Final.rds")
cat("Cells:", ncol(seurat_obj), "| Genes:", nrow(seurat_obj), "\n")

cat("\n=== 2. RUNNING DECONTX (BAYESIAN AMBIENT RNA SUBTRACTION) ===\n")
# Extract raw integer counts (required for Poisson/Negative Binomial models)
raw_counts <- GetAssayData(seurat_obj, assay = "RNA", layer = "counts")

# Run DecontX grouped by 'Sample' (vital because WT and CER have vastly different soup profiles)
# We omit 'z' (cluster labels) so DecontX uses unsupervised UMAP clusters. 
# This prevents it from accidentally erasing genuine Acinar-to-Ductal metaplasia (ADM) markers.
decontX_results <- decontX(x = raw_counts, batch = seurat_obj$Sample)

# Add the decontaminated matrix back to Seurat as a new assay
seurat_obj[["DecontX"]] <- CreateAssayObject(counts = decontX_results$decontXcounts)
seurat_obj$Contamination_Fraction <- decontX_results$contamination

cat("\n=== 3. EVALUATING SOUP SUBTRACTION ===\n")
cat("Mean Contamination per Sample:\n")
print(tapply(seurat_obj$Contamination_Fraction, seurat_obj$Sample, mean))

# Compare Ano6 and Lyz2 before and after decontamination
assess_soup <- function(assay_name, label) {
  DefaultAssay(seurat_obj) <- assay_name
  counts <- GetAssayData(seurat_obj, layer = "counts")
  
  # Fetch data for Acinar (CER)
  acinar_cer_idx <- which(seurat_obj$annotated_clusters == "Acinar" & seurat_obj$orig.ident == "CER")
  stellate_cer_idx <- which(seurat_obj$annotated_clusters == "Activated_Pancreatic_Stellate_1" & seurat_obj$orig.ident == "CER")
  
  acinar_ano6 = sum(counts["Ano6", acinar_cer_idx])
  acinar_lyz2_det = mean(counts["Lyz2", acinar_cer_idx] > 0) * 100
  
  stellate_ano6 = sum(counts["Ano6", stellate_cer_idx])
  stellate_lyz2_det = mean(counts["Lyz2", stellate_cer_idx] > 0) * 100
  
  cat(sprintf("\n--- %s ---\n", label))
  cat(sprintf("CER Acinar   -> Ano6 Total Counts: %d | Lyz2 Detection: %.2f%%\n", round(acinar_ano6), acinar_lyz2_det))
  cat(sprintf("CER Stellate -> Ano6 Total Counts: %d | Lyz2 Detection: %.2f%%\n", round(stellate_ano6), stellate_lyz2_det))
}

assess_soup("RNA", "PRE-DECONTX (RAW COUNTS)")
assess_soup("DecontX", "POST-DECONTX (CLEAN COUNTS)")

cat("\n=== 4. SAVING DECONTAMINATED OBJECT ===\n")
saveRDS(seurat_obj, "pancreas_decontx_clean.rds")
cat("Saved: pancreas_decontx_clean.rds\n")