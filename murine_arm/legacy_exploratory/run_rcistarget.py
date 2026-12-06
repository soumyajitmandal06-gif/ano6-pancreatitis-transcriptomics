import os
import pickle
import pandas as pd
from pyscenic.prune import prune2df
from pyscenic.utils import modules_from_adjacencies
from ctxcore.rnkdb import FeatherRankingDatabase

if __name__ == '__main__':
    print("1. Loading adjacencies and expression matrix...")
    adjacencies = pd.read_csv("adjacencies.tsv", sep='\t')
    ex_mtx = pd.read_csv("acinar_grn_raw.csv", index_col=0)

    # Cache modules so we never have to wait 3 minutes to recalculate Pearson correlations
    if os.path.exists("modules_cached.pkl"):
        print("2. Loading pre-computed co-expression modules from cache...")
        with open("modules_cached.pkl", "rb") as f:
            modules = pickle.load(f)
    else:
        print("2. Generating co-expression modules (with dropout masking enabled for sparse genes)...")
        modules = list(modules_from_adjacencies(
            adjacencies, 
            ex_mtx, 
            rho_mask_dropouts=True
        ))
        with open("modules_cached.pkl", "wb") as f:
            pickle.dump(modules, f)
        print(f"   Saved {len(modules)} modules to modules_cached.pkl")

    print("3. Initializing motif ranking database...")
    # Correct constructor parameter: fname (not url)
    db = FeatherRankingDatabase(
        fname="mm10__refseq-r80__500bp_up_and_100bp_down_tss.mc9nr.genes_vs_motifs.rankings.feather",
        name="mm10_500bp"
    )

    print("4. Running RcisTarget (Motif Enrichment)...")
    # Pass the first three arguments positionally to avoid API keyword mismatches
    df_motifs = prune2df(
        [db],
        modules,
        "motifs-v9-nr.mgi-m0.001-o0.0.tbl",
        client_or_address="custom_multiprocessing",
        num_workers=2
    )

    print("5. Saving motif-backed regulons...")
    # CRITICAL: Keep index=True because TF and MotifID are stored in the MultiIndex!
    df_motifs.to_csv("motifs.csv", index=True)

    # 6. Safely parse the MultiIndex DataFrame for Ano6
    if not df_motifs.empty:
        # Flatten the MultiIndex for clean inspection
        df_flat = df_motifs.reset_index()
        target_col = ('Enrichment', 'TargetGenes')
        nes_col = ('Enrichment', 'NES')
        auc_col = ('Enrichment', 'AUC')

        # Convert the list of tuples to string before searching for 'Ano6'
        ano6_mask = df_flat[target_col].astype(str).str.contains('Ano6', na=False)
        ano6_motifs = df_flat[ano6_mask]

        print(f"\nSUCCESS: Found {len(ano6_motifs)} motif-enriched entries targeting Ano6.")
        if not ano6_motifs.empty:
            summary = pd.DataFrame({
                'TF': ano6_motifs['TF'],
                'MotifID': ano6_motifs['MotifID'],
                'NES': ano6_motifs[nes_col],
                'AUC': ano6_motifs[auc_col]
            }).drop_duplicates().sort_values(by='NES', ascending=False)
            print("\n--- MOTIF-BACKED REGULATORS OF ANO6 (500bp TSS) ---")
            print(summary.to_string(index=False))
        else:
            print("\nNOTE: Motifs were enriched globally, but Ano6 was pruned out of the 500bp TSS window.")
            print("If this happens, we will either relax rank_threshold=5000 or include the 10kb distal enhancer database.")
    else:
        print("\nWARNING: No motifs were enriched across the entire dataset.")