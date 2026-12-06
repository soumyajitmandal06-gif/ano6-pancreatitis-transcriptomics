import scanpy as sc

print("1. Loading the massive global matrix...")
adata = sc.read_h5ad("pancreas_grn_raw.h5ad")

print("2. Quarantining the Acinar lineages...")
# We use the exact metadata column you established in Seurat
acinar_adata = adata[adata.obs['annotated_clusters'].str.contains('Acinar', na=False, case=False)].copy()

print("3. Dropping silent genes to save memory...")
# If a gene is never expressed in acinar cells, calculating its regression is a waste of CPU
sc.pp.filter_genes(acinar_adata, min_cells=3)

print(f"Success! Quarantined Acinar Matrix: {acinar_adata.n_obs} cells and {acinar_adata.n_vars} genes.")
acinar_adata.write("acinar_grn_raw.h5ad")