# Load Libraries
library(Matrix)
library(Seurat)
library(SoupX)
library(DropletUtils)
library(SingleCellExperiment)
library(scDblFinder)

kallisto_out <- "kb_output_cer/counts_unfiltered/"

cat("Loading CER Kallisto Matrix...\n")
mat <- readMM(paste0(kallisto_out, "cells_x_genes.mtx"))
mat <- t(mat)

gene_names <- read.table(paste0(kallisto_out, "cells_x_genes.genes.names.txt"), header = FALSE, stringsAsFactors = FALSE)$V1
barcodes <- read.table(paste0(kallisto_out, "cells_x_genes.barcodes.txt"), header = FALSE, stringsAsFactors = FALSE)$V1

rownames(mat) <- make.unique(gene_names)
colnames(mat) <- barcodes

cat("Pre-filtering dead droplets...\n")
tot_counts <- colSums(mat)
mat <- mat[, tot_counts >= 10]
gc()

cat("Isolating real cells using manual biological threshold...\n")
# THE FIX: Bypassing the blinded barcodeRanks algorithm.
# We manually enforce a 100 UMI threshold to define a viable cell in this shallow dataset.
tot_counts <- colSums(mat)
cell_bcs <- colnames(mat)[tot_counts > 100]
toc <- mat[, cell_bcs]
cat(sprintf("Identified %d true cells and %d background droplets.\n", length(cell_bcs), ncol(mat) - length(cell_bcs)))

cat("Running lightweight clustering for SoupX...\n")
seu <- CreateSeuratObject(counts = toc)
seu <- NormalizeData(seu, verbose = FALSE)
seu <- FindVariableFeatures(seu, nfeatures = 1000, verbose = FALSE)
seu <- ScaleData(seu, features = VariableFeatures(seu), verbose = FALSE)
seu <- RunPCA(seu, npcs = 15, verbose = FALSE)
seu <- FindNeighbors(seu, dims = 1:10, verbose = FALSE)
seu <- FindClusters(seu, resolution = 0.5, verbose = FALSE)
gc()

cat("Executing SoupX Ambient RNA Subtraction...\n")
sc <- SoupChannel(tod = mat, toc = toc, calcSoupProfile = FALSE)
sc <- estimateSoup(sc)
sc <- setClusters(sc, setNames(seu$seurat_clusters, colnames(seu)))
sc <- autoEstCont(sc)
clean_mat <- adjustCounts(sc)

cat("Building SingleCellExperiment for Doublet Detection...\n")
sce <- SingleCellExperiment(assays = list(counts = clean_mat))
gc()

cat("Executing scDblFinder...\n")
set.seed(42)
sce <- scDblFinder(sce)

singlets <- sum(sce$scDblFinder.class == "singlet")
doublets <- sum(sce$scDblFinder.class == "doublet")
cat(sprintf("Hunt Complete: Found %d true cells and %d artificial doublets.\n", singlets, doublets))

cat("Mathematically purging doublets...\n")
sce_clean <- sce[, sce$scDblFinder.class == "singlet"]
clean_counts <- counts(sce_clean)

cat("Exporting Purified CER Matrix to Universal 10x Format...\n")
write10xCounts("final_qc_data_cer", clean_counts, overwrite = TRUE)

cat("CER Sample Quality Control Complete. Both samples are now ready for DESeq2.\n")
