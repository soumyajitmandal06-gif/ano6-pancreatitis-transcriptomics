import os
import sys
import warnings
from unittest.mock import MagicMock

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. THE NUCLEAR DEPENDENCY BYPASS (SHIELD MUST DEPLOY FIRST)
# ==============================================================================
class GhostImporter:
    def find_spec(self, fullname, path, target=None):
        if fullname.split('.')[0] in ['gimmemotifs', 'pybedtools', 'genomepy', 'goatools', 'biofluff']:
            from importlib.machinery import ModuleSpec
            from importlib.abc import Loader
            class GhostLoader(Loader):
                def create_module(self, spec):
                    mock = MagicMock()
                    mock.__path__ = []  
                    mock.__name__ = fullname
                    mock.__version__ = "1.0.0"
                    mock.__file__ = f"/ghost_dir/{fullname.replace('.', '/')}.py"
                    return mock
                def exec_module(self, module): pass
            return ModuleSpec(fullname, GhostLoader())
        return None

sys.meta_path.insert(0, GhostImporter())

v_mock = MagicMock()
v_mock.__name__ = "velocyto.speedboosted"
v_mock.__version__ = "1.0.0"
sys.modules['velocyto.speedboosted'] = v_mock

# ==============================================================================
# SAFE ZONE: THE SHIELD IS UP. WE CAN NOW IMPORT THE DATA LIBRARIES.
# ==============================================================================
import numpy as np
import pandas as pd
import scanpy as sc
import celloracle as co
from sklearn.linear_model import LinearRegression

# ==============================================================================
# 2. DATA LOADING, FILTERING, AND K-NEAREST NEIGHBOR IMPUTATION
# ==============================================================================
if __name__ == '__main__':
    np.random.seed(42)

    print("1. Loading and orienting Acinar Expression Matrix...")
    df_raw = pd.read_csv("acinar_grn_raw.csv", index_col=0)
    
    if "Ano6" in df_raw.columns or "Krt19" in df_raw.columns:
        adata = sc.AnnData(df_raw.astype(np.float32))
    else:
        df_raw = df_raw.T
        adata = sc.AnnData(df_raw.astype(np.float32))

    sc.pp.filter_genes(adata, min_cells=1)

    # RESTORED: Mandatory CellOracle metadata setup
    adata.obs["cluster"] = "Acinar"
    adata.layers["raw_count"] = adata.X.copy()

    # RESTORED: HVG Filtering to strip out 14k noise genes and speed up KNN
    print("2. Isolating HVGs to eliminate background noise...")
    essential_genes = ['Ano6', 'Zeb2', 'Klf6', 'Krt19', 'Reg3g']
    adata_tmp = adata.copy()
    sc.pp.normalize_total(adata_tmp, target_sum=1e4)
    sc.pp.log1p(adata_tmp)
    sc.pp.highly_variable_genes(adata_tmp, n_top_genes=2000)
    
    for g in essential_genes:
        if g in adata_tmp.var_names:
            adata_tmp.var.loc[g, 'highly_variable'] = True
            
    adata = adata[:, adata_tmp.var['highly_variable']].copy()

    print("3. Computing PCA & KNN imputation to smooth technical dropout...")
    adata_norm = adata.copy()
    sc.pp.normalize_total(adata_norm, target_sum=1e4)
    sc.pp.log1p(adata_norm)
    n_comps = min(50, adata.shape[0] - 1, adata.shape[1] - 1)
    sc.tl.pca(adata_norm, svd_solver='arpack', n_comps=n_comps)
    sc.pp.neighbors(adata_norm, n_neighbors=15, n_pcs=min(30, n_comps))
    sc.tl.umap(adata_norm)
    
    adata.obsm["X_pca"] = adata_norm.obsm["X_pca"]
    adata.obsm["X_umap"] = adata_norm.obsm["X_umap"]
    
    oracle = co.Oracle()
    oracle.import_anndata_as_raw_count(adata=adata, cluster_column_name="cluster", embedding_name="X_umap")
    oracle.perform_PCA()
    
    n_pca = min(30, oracle.pcs.shape[1])
    k_neighbors = max(10, min(50, int(adata.shape[0] * 0.025)))
    oracle.knn_imputation(n_pca_dims=n_pca, k=k_neighbors, balanced=True, b_sight=k_neighbors*8, b_maxl=k_neighbors*4)

    imputed_df = pd.DataFrame(
        oracle.adata.layers["imputed_count"], 
        index=oracle.adata.obs_names, 
        columns=oracle.adata.var_names
    )

    # ==========================================================================
    # 3. CAUSAL MEDIATION ANALYSIS (Bootstrapped 1000x)
    # ==========================================================================
    print("\n4. Executing Causal Mediation Analysis (Ano6 -> EMT Mediators -> ADM Targets)...")
    
    X_gene = 'Ano6'
    mediators = ['Zeb2', 'Klf6']
    Y_genes = ['Krt19', 'Reg3g']
    
    n_iterations = 1000
    n_cells = len(imputed_df)
    
    missing = [g for g in [X_gene] + mediators + Y_genes if g not in imputed_df.columns]
    if missing:
        print(f"CRITICAL ERROR: Genes {missing} were lost during filtering. Cannot compute.")
        sys.exit(1)

    for Y_gene in Y_genes:
        print(f"\n--- TARGET: {Y_gene} ---")
        for M_gene in mediators:
            boot_mediation_effects = np.zeros(n_iterations)
            
            for i in range(n_iterations):
                # 1. Bootstrap sample cells with replacement
                idx = np.random.choice(n_cells, size=n_cells, replace=True)
                X = imputed_df[X_gene].values[idx].reshape(-1, 1)
                M = imputed_df[M_gene].values[idx]
                Y = imputed_df[Y_gene].values[idx]
                
                # 2. Path A: Regress Mediator (M) on Source (X)
                model_A = LinearRegression().fit(X, M)
                a_weight = model_A.coef_[0]
                
                # 3. Path B: Regress Target (Y) on both Source (X) AND Mediator (M)
                X_and_M = np.column_stack((X, M))
                model_B = LinearRegression().fit(X_and_M, Y)
                b_weight = model_B.coef_[1] 
                
                # 4. Mediation Effect = Path A * Path B
                boot_mediation_effects[i] = a_weight * b_weight
                
            # 5. Compute Exact 95% Confidence Intervals
            mean_effect = np.mean(boot_mediation_effects)
            ci_lower = np.percentile(boot_mediation_effects, 2.5)
            ci_upper = np.percentile(boot_mediation_effects, 97.5)
            
            is_significant = "SIGNIFICANT" if (ci_lower > 0 or ci_upper < 0) else "NS (Crosses 0)"
            
            print(f"   Mediator: {M_gene:4} | Mean Causal Effect: {mean_effect:+.6f} | 95% CI: [{ci_lower:+.6f}, {ci_upper:+.6f}] | {is_significant}")