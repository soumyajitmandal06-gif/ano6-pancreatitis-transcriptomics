import pandas as pd
from arboreto.algo import grnboost2
from dask.distributed import Client, LocalCluster

def main():
    print("1. Loading Flattened Acinar Matrix...")
    ex_matrix = pd.read_csv("acinar_grn_raw.csv", index_col=0)

    print("2. Validating Transcription Factor Intersection...")
    with open("mm_mgi_tfs.txt", "r") as f:
        tfs = [line.strip() for line in f.readlines()]

    overlap = list(set(tfs).intersection(set(ex_matrix.columns)))
    print(f"-> Found {len(overlap)} known transcription factors in your matrix.")

    if len(overlap) == 0:
        print("\nCRITICAL FAILURE: Zero transcription factors matched.")
    else:
        print("\n3. overriding default memory limits...")
        # We drop to 2 workers to prevent memory splintering. 
        # memory_limit='0' disables the artificial Dask panic and lets WSL manage the RAM natively.
        cluster = LocalCluster(n_workers=2, threads_per_worker=1, memory_limit='0')
        client = Client(cluster)

        print("\n4. Igniting GRNBoost2 (Parallel Random Forest Regressions)...")
        # Pass the custom client directly into the algorithm
        network = grnboost2(expression_data=ex_matrix, tf_names=tfs, client_or_address=client)

        print("\n5. Saving adjacencies.tsv...")
        network.to_csv("adjacencies.tsv", index=False, sep='\t')
        
        client.close()
        print("SUCCESS! Regulon targets mapped.")

if __name__ == '__main__':
    main()