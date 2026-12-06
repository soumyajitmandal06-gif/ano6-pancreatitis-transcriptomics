suppressMessages(library(Seurat))
suppressMessages(library(DESeq2))
suppressMessages(library(dplyr))

cat("Loading Master Seurat Object...\n")
merged_obj <- readRDS("Pancreas_WT_CER_Final.rds")

# Ensure the sample labels (WT1, WT2, CER1, CER2) are extracted
merged_obj$Sample <- merged_obj$orig.ident 
merged_obj$Condition <- ifelse(grepl("WT", merged_obj$Sample), "WT", "CER")

targets <- c("Acinar", "Ductal", "Macrophages_1", "Activated_Pancreatic_Stellate_1")

cat("\n====================================================================\n")
cat("      TRUE PSEUDOBULK (DESeq2) - Ano6 EXPRESSION                    \n")
cat("====================================================================\n")

for (target in targets) {
  cat(sprintf("\n--- Evaluating %s Lineage ---\n", target))
  
  # Quarantine the lineage
  sub_obj <- subset(merged_obj, annotated_clusters == target)
  
  # Calculate dropout/detection rate BEFORE pseudobulking
  cells_WT <- sum(sub_obj$Condition == "WT")
  cells_CER <- sum(sub_obj$Condition == "CER")
  
  ano6_counts <- GetAssayData(sub_obj, layer = "counts")["Ano6", ]
  
  pct_WT <- sum(ano6_counts[sub_obj$Condition == "WT"] > 0) / cells_WT * 100
  pct_CER <- sum(ano6_counts[sub_obj$Condition == "CER"] > 0) / cells_CER * 100
  
  cat(sprintf("Detection Rate: WT = %.2f%% (%d cells), CER = %.2f%% (%d cells)\n", 
              pct_WT, cells_WT, pct_CER, cells_CER))
  
  # Aggregate raw counts by Sample (The Pseudobulk)
  pseudo_counts <- AggregateExpression(sub_obj, assays = "RNA", return.seurat = FALSE, group.by = "Sample")$RNA
  
  # Extract Ano6 specifically
  if ("Ano6" %in% rownames(pseudo_counts)) {
    ano6_sample_counts <- pseudo_counts["Ano6", ]
    cat("Raw Pseudobulk Counts:\n")
    print(ano6_sample_counts)
    
    # Setup DESeq2
    sample_meta <- data.frame(row.names = colnames(pseudo_counts),
                              Condition = ifelse(grepl("WT", colnames(pseudo_counts)), "WT", "CER"))
    
    # DESeq2 requires at least 2 samples per condition to estimate dispersion
    if(sum(sample_meta$Condition == "WT") >= 2 && sum(sample_meta$Condition == "CER") >= 2) {
        dds <- DESeqDataSetFromMatrix(countData = pseudo_counts, colData = sample_meta, design = ~ Condition)
        
        # Suppress standard output to keep terminal clean, we only want the Ano6 result
        dds <- suppressMessages(DESeq(dds)) 
        res <- results(dds, contrast = c("Condition", "CER", "WT"))
        
        cat(sprintf("DESeq2 Result (CER vs WT):\nlog2FC: %.3f | p-val: %.5f | p-adj: %.5f\n", 
                    res["Ano6", "log2FoldChange"], res["Ano6", "pvalue"], res["Ano6", "padj"]))
    } else {
        cat("DESeq2 aborted: Insufficient replicates in this lineage to estimate dispersion.\n")
    }
    
  } else {
    cat("Ano6 completely undetected in this lineage.\n")
  }
}
cat("\nAnalysis Complete.\n")
