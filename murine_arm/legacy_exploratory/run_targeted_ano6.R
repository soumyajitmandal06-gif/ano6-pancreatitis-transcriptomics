library(Seurat)

cat("Loading the Master Seurat Object (Pancreas_WT_CER_Final.rds)...\n")
merged_obj <- readRDS("Pancreas_WT_CER_Final.rds")

# Ensure the 'Condition' is strictly set based on the original project names (WT or CER)
merged_obj$Condition <- merged_obj$orig.ident

# Define the exact biological targets based on your metadata output
targets <- c("Acinar", "Ductal", "Macrophages_1", "Activated_Pancreatic_Stellate_1")

cat("\n======================================================\n")
cat("      Ano6 CELL-TYPE SPECIFIC DIFFERENTIAL EXPRESSION  \n")
cat("======================================================\n")

for (target in targets) {
  cat(sprintf("\n--- Isolating %s ---\n", target))
  
  # Mathematically quarantine the specific cell type
  sub_obj <- subset(merged_obj, annotated_clusters == target)
  
  # Set the identities for comparison (CER vs WT)
  Idents(sub_obj) <- "Condition"
  
  # Force the algorithm to calculate Ano6 specifically, bypassing significance thresholds
  res <- tryCatch({
    FindMarkers(sub_obj, features = "Ano6", ident.1 = "CER", ident.2 = "WT", logfc.threshold = 0, min.pct = 0)
  }, error = function(e) {
    return(NULL)
  })
  
  if (!is.null(res) && nrow(res) > 0) {
    print(res)
  } else {
    cat("Ano6 was completely undetected in this lineage.\n")
  }
}
cat("\nTargeted Analysis Complete.\n")
