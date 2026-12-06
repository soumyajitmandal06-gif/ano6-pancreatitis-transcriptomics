import scanpy as sc

print("1. Loading the quarantined acinar h5ad...")
adata = sc.read_h5ad("acinar_grn_raw.h5ad")

print("2. Flattening matrix to a raw CSV (this takes ~15 seconds)...")
# .to_df() converts the sparse matrix into a dense pandas dataframe, 
# which is then written to disk as a plain text file.
adata.to_df().to_csv("acinar_grn_raw.csv")

print("Success! The data is free of HDF5 dependencies.")