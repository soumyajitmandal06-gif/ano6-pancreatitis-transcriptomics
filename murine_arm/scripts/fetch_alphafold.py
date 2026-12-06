import urllib.request
import json
import os

def evaluate_3d_structure():
    uniprot_id = "Q6P9J9"
    api_url = f"https://alphafold.ebi.ac.uk/api/prediction/{uniprot_id}"

    print(f"1. Querying AlphaFold2 API for {uniprot_id}...")
    try:
        req = urllib.request.Request(api_url, headers={'User-Agent': 'Python/Biochemistry_Pipeline'})
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
    except Exception as e:
        print(f"API Error: {e}")
        return

    pdb_url = data[0]["pdbUrl"]
    pdb_file = f"AF-{uniprot_id}-model.pdb"

    print(f"2. Downloading 3D atomic coordinates from:\n   {pdb_url}")
    if not os.path.exists(pdb_file):
        urllib.request.urlretrieve(pdb_url, pdb_file)
    print(f"   Saved as {pdb_file}")

    # 3. Parse the PDB file to extract pLDDT (Confidence) scores
    # In an AlphaFold PDB, the pLDDT score is hardcoded into the B-factor column (chars 60-66)
    print("\n3. Parsing atomic records for target residues...")
    
    target_residues = {49: [], 157: []}
    domain_scores = {"N-Terminus (1-301)": [], "TM Core (302-858)": []}

    with open(pdb_file, "r") as f:
        for line in f:
            # We strictly parse "CA" (Alpha Carbon) atoms to evaluate the backbone rigidity
            if line.startswith("ATOM  ") and " CA " in line: 
                res_num = int(line[22:26].strip())
                plddt = float(line[60:66].strip())
                
                if res_num in target_residues:
                    target_residues[res_num].append(plddt)
                    
                if 1 <= res_num <= 301:
                    domain_scores["N-Terminus (1-301)"].append(plddt)
                elif 302 <= res_num <= 858:
                    domain_scores["TM Core (302-858)"].append(plddt)

    print("\n--- AlphaFold2 Domain Confidence (pLDDT) ---")
    for domain, scores in domain_scores.items():
        if scores:
            avg_score = sum(scores) / len(scores)
            print(f"   {domain:20} | Average pLDDT: {avg_score:.1f}/100")

    print("\n--- Target MAPK/ERK Substrate Accessibility ---")
    for res, scores in target_residues.items():
        if scores:
            print(f"   Residue {res:03d} (MAPK motif) | Alpha Carbon pLDDT Score: {scores[0]:.1f}/100")
        else:
            print(f"   Residue {res:03d} not found in model.")

if __name__ == "__main__":
    evaluate_3d_structure()