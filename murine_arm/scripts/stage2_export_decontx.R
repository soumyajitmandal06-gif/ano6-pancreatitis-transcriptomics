# stage2_export_decontx.R
suppressMessages(library(Seurat))
suppressMessages(library(Matrix))

cat("=== EXPORTING DECONTX CLEAN MATRIX & METADATA FOR PYTHON ===\n")
seurat_obj <- readRDS("pancreas_decontx_lineage_clean.rds")

clean_counts <- GetAssayData(seurat_obj, assay = "DecontX", layer = "counts")
writeMM(clean_counts, file = "decontx_clean_counts.mtx")
writeLines(rownames(clean_counts), con = "decontx_genes.tsv")
writeLines(colnames(clean_counts), con = "decontx_barcodes.tsv")

meta_out <- seurat_obj@meta.data[, c("orig.ident", "Sample", "nCount_RNA", "nFeature_RNA",
                                     "percent.mt", "annotated_clusters", "Clean_Lineage",
                                     "Stellate_State", "Parent_Class", "Contamination_Fraction")]
write.csv(meta_out, file = "decontx_metadata.csv", row.names = TRUE)
cat("Export complete: decontx_clean_counts.mtx & decontx_metadata.csv\n")