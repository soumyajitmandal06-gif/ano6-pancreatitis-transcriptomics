import scanpy as sc
import pandas as pd
import scipy.io as sio

print("1. Loading R extraction files...")
# Load the sparse matrix
matrix = sio.mmread("pancreas_raw_matrix.mtx")

# Load barcodes (cells) and genes (features)
barcodes = pd.read_csv("pancreas_barcodes.tsv", sep="\t", header=None)[0]
genes = pd.read_csv("pancreas_genes.tsv", sep="\t", header=None)[0]

# Load metadata
metadata = pd.read_csv("pancreas_metadata.csv", index_col=0)

print("2. Fusing into AnnData object...")
# CRITICAL PARAMETER: matrix.T
# R packages (Seurat) structure matrices as [Genes x Cells]. 
# Python packages (Scanpy/SCENIC) require matrices as [Cells x Genes]. 
# The .T transposes the matrix to prevent a catastrophic dimensional mismatch.
adata = sc.AnnData(X=matrix.T.tocsr())

# Assign the labels
adata.obs_names = barcodes
adata.var_names = genes
adata.obs = metadata

print("3. Saving to disk...")
adata.write("pancreas_grn_raw.h5ad")

print(f"Success! AnnData created with {adata.n_obs} cells and {adata.n_vars} genes.")