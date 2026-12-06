# Load Libraries
library(Matrix)
library(Seurat)
library(SoupX)
library(DropletUtils)

# 1. Define Paths to Kallisto Output
kallisto_out <- "kb_output/counts_unfiltered/"

# 2. Load the Matrix into R
cat("Loading Kallisto Matrix...\n")
mat <- readMM(paste0(kallisto_out, "cells_x_genes.mtx"))

# Kallisto outputs Cells x Genes. Seurat/SoupX rigorously expect Genes x Cells.
# We must mathematically transpose the matrix here.
mat <- t(mat)

# Load Row (Gene) and Column (Barcode) names
gene_names <- read.table(paste0(kallisto_out, "cells_x_genes.genes.names.txt"), header = FALSE, stringsAsFactors = FALSE)$V1
barcodes <- read.table(paste0(kallisto_out, "cells_x_genes.barcodes.txt"), header = FALSE, stringsAsFactors = FALSE)$V1

# Assign dimnames to the now-transposed matrix
rownames(mat) <- make.unique(gene_names)
colnames(mat) <- barcodes

# 3. Separate Real Cells from Empty Droplets
cat("Mathematically isolating real cells from background soup...\n")
# Calculate barcode ranks to find the inflection point (knee)
br <- barcodeRanks(mat)
inflection <- metadata(br)$inflection

# Filter: Only keep droplets with UMIs above the inflection point
tot_counts <- colSums(mat)
cell_bcs <- barcodes[tot_counts > inflection]
toc <- mat[, cell_bcs]
cat(sprintf("Identified %d true cells and %d empty droplets.\n", length(cell_bcs), ncol(mat) - length(cell_bcs)))

# 4. Quick Seurat Clustering (SoupX requires clusters to estimate contamination)
cat("Running lightweight clustering for SoupX...\n")
seu <- CreateSeuratObject(counts = toc)
seu <- NormalizeData(seu, verbose = FALSE)
seu <- FindVariableFeatures(seu, verbose = FALSE)
# We strictly scale only variable features to prevent blowing up your 7.2 GB of RAM
seu <- ScaleData(seu, features = VariableFeatures(seu), verbose = FALSE)
seu <- RunPCA(seu, verbose = FALSE)
seu <- FindNeighbors(seu, dims = 1:15, verbose = FALSE)
seu <- FindClusters(seu, resolution = 0.5, verbose = FALSE)

# 5. Run SoupX
cat("Executing SoupX Ambient RNA Subtraction...\n")
# tod = Table of Droplets (raw matrix), toc = Table of Cells (filtered matrix)
sc <- SoupChannel(tod = mat, toc = toc, calcSoupProfile = FALSE)
sc <- estimateSoup(sc)
# Feed the Seurat clusters into SoupX
sc <- setClusters(sc, setNames(seu$seurat_clusters, colnames(seu)))
sc <- autoEstCont(sc)
clean_mat <- adjustCounts(sc)

# 6. Save the Cleaned Matrix
cat("Saving Cleaned Matrix...\n")
saveRDS(clean_mat, file = "clean_soup_matrix.rds")
cat("Quality Control Step 1 Complete.\n")
