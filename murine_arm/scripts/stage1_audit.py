import os
import glob
import numpy as np
import pandas as pd

print("=== 1. SCANNING PROJECT DIRECTORY FOR DATA OBJECTS ===")
extensions = ["*.rds", "*.RDS", "*.h5ad", "*.h5", "*.mtx*", "*.csv", "*.tsv*"]
found_files = []
for ext in extensions:
    found_files.extend(glob.glob(os.path.join(".", "**", ext), recursive=True))

for f in sorted(set(found_files)):
    size_mb = os.path.getsize(f) / (1024 * 1024)
    print(f"Found: {f} ({size_mb:.2f} MB)")

# Automatically inspect any AnnData (.h5ad) files from Phase 3/4
h5ad_files = [f for f in found_files if f.endswith(".h5ad")]
if h5ad_files:
    import scanpy as sc
    for hf in h5ad_files:
        print(f"\n=== 2. AUDITING ANNDATA OBJECT: {hf} ===")
        adata = sc.read_h5ad(hf)
        print(f"Shape: {adata.n_obs} cells x {adata.n_vars} genes")
        print(f"Metadata columns (obs): {list(adata.obs.columns)}")
        
        # Check mitochondrial ceiling to solve the Section 2 Violin Plot mystery
        mt_cols = [c for c in adata.obs.columns if "mt" in c.lower() or "mito" in c.lower()]
        for mc in mt_cols:
            print(f"Mito column '{mc}' -> Min: {adata.obs[mc].min():.2f}, Max: {adata.obs[mc].max():.2f}, Median: {adata.obs[mc].median():.2f}")
            
        # Check key genes: Ano6, ADM markers, and Macrophage soup markers
        check_genes = ["Ano6", "Krt8", "Krt18", "Krt19", "Reg3g", "Lyz2", "Cd68", "C1qa", "Col1a1", "Spp1"]
        present_genes = [g for g in check_genes if g in adata.var_names]
        print(f"Tracked genes present in matrix: {present_genes}")