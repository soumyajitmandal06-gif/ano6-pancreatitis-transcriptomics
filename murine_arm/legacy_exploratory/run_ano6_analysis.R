library(Seurat)

# 1. Load Wild Type Data
cat("Loading Wild Type Matrix and Metadata...\n")
wt_counts <- read.delim("GSE188819_WT_counts.txt.gz", row.names = 1, check.names = FALSE)
wt_meta <- read.delim("GSE188819_WT_metadata.txt.gz", row.names = 1, check.names = FALSE)
wt <- CreateSeuratObject(counts = wt_counts, meta.data = wt_meta, project = "WT")

# 2. Load Disease (Cerulein) Data
cat("Loading Cerulein Matrix and Metadata...\n")
cer_counts <- read.delim("GSE188819_CER_counts.txt.gz", row.names = 1, check.names = FALSE)
cer_meta <- read.delim("GSE188819_CER_metadata.txt.gz", row.names = 1, check.names = FALSE)
cer <- CreateSeuratObject(counts = cer_counts, meta.data = cer_meta, project = "CER")

# 3. Merge, Join Layers, and Normalize
cat("Merging datasets and collapsing partitioned data layers...\n")
merged_obj <- merge(wt, y = cer)

# THE FIX: Mathematically unify the partitioned matrices
merged_obj <- JoinLayers(merged_obj)

cat("Normalizing sequencing depth...\n")
merged_obj <- NormalizeData(merged_obj, verbose = FALSE)

# 4. Differential Expression of Ano6
cat("Calculating Differential Expression for Ano6 (CER vs WT)...\n")
Idents(merged_obj) <- "orig.ident"
ano6_de <- FindMarkers(merged_obj, features = "Ano6", ident.1 = "CER", ident.2 = "WT", logfc.threshold = 0, min.pct = 0)

cat("\n======================================================\n")
cat("      Ano6 DIFFERENTIAL EXPRESSION RESULTS            \n")
cat("======================================================\n")
print(ano6_de)
cat("======================================================\n")

saveRDS(merged_obj, "Pancreas_WT_CER_Final.rds")
cat("\nPipeline Complete. Master Object Saved.\n")
