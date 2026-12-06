import pandas as pd

print("1. Loading GRN adjacencies matrix...")
# The file is tab-separated, so we use sep='\t'
df = pd.read_csv("adjacencies.tsv", sep='\t')

# pySCENIC outputs three columns: TF, target, importance
target_gene = "Ano6"

print(f"2. Isolating upstream regulators for {target_gene}...")
# Filter for our gene and sort by the highest mathematical importance
ano6_regulators = df[df['target'] == target_gene].sort_values(by='importance', ascending=False)

if ano6_regulators.empty:
    print(f"\nCRITICAL: {target_gene} was not found as a target. Let's check alternative nomenclature (e.g., ANO6).")
else:
    print(f"\nSUCCESS: Found {len(ano6_regulators)} Transcription Factors targeting {target_gene}.")
    print("\n--- TOP 15 MASTER REGULATORS ---")
    print(ano6_regulators.head(15).to_string(index=False))