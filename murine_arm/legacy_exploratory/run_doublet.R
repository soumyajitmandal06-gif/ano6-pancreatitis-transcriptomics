# Load Libraries
library(Matrix)
library(SingleCellExperiment)
library(scDblFinder)
library(DropletUtils)

cat("Loading SoupX Cleaned Matrix...\n")
# Load the matrix you just purified
mat <- readRDS("clean_soup_matrix.rds")

# scDblFinder requires a SingleCellExperiment object
cat("Building SingleCellExperiment object...\n")
sce <- SingleCellExperiment(assays = list(counts = mat))
gc() # Clear RAM

cat("Executing Machine Learning Doublet Detection...\n")
# We set a seed so the machine-learning classifier is perfectly reproducible
set.seed(42)
sce <- scDblFinder(sce)

# Tally and report the damage
singlets <- sum(sce$scDblFinder.class == "singlet")
doublets <- sum(sce$scDblFinder.class == "doublet")
cat(sprintf("Hunt Complete: Found %d true cells and %d artificial doublets.\n", singlets, doublets))

cat("Mathematically purging doublets from matrix...\n")
# Filter the object to ONLY keep singlets
sce_clean <- sce[, sce$scDblFinder.class == "singlet"]
clean_counts <- counts(sce_clean)
gc() # Clear RAM

cat("Exporting Purified Matrix to Universal 10x Format...\n")
# This creates a folder containing the matrix, barcodes, and genes
# Universally readable by both Seurat (R) and Scanpy (Python)
write10xCounts("final_qc_data", clean_counts, overwrite = TRUE)

cat("Quality Control Step 2 Complete. Pipeline Phase II finished.\n")
