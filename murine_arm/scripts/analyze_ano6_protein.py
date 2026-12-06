import urllib.request
import json
import re

def analyze_ano6():
    uniprot_id = "Q6P9J9"
    url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.json"
    
    print(f"1. Fetching canonical murine Ano6 ({uniprot_id}) from UniProt...")
    req = urllib.request.Request(url, headers={'User-Agent': 'Python/Biochemistry_Pipeline'})
    
    try:
        with urllib.request.urlopen(req) as response:
            data = json.loads(response.read().decode())
    except Exception as e:
        print(f"Error fetching data: {e}")
        return
        
    sequence = data["sequence"]["value"]
    print(f"   Success: Loaded {len(sequence)} amino acids.\n")
    
    features = data.get("features", [])
    
    print("2. Mapping Structural Topology (Transmembrane Helices):")
    tm_domains = []
    for f in features:
        if f.get("type") == "Transmembrane":
            start = f["location"]["start"]["value"]
            end = f["location"]["end"]["value"]
            desc = f.get("description", "Helical")
            tm_domains.append((start, end))
            print(f"   TM Helix: Residues {start:3d} - {end:3d} | {desc}")
            
    print("\n3. Mapping Calcium-Binding Pocket (Catalytic Core):")
    for f in features:
        if f.get("type") == "Binding site" and "calcium" in f.get("description", "").lower():
            start = f["location"]["start"]["value"]
            print(f"   Residue {sequence[start-1]}{start}: {f['description']}")
            
    print("\n4. Scanning Cytoplasmic Termini for Stress-Kinase Motifs:")
    # Calculate N-term and C-term boundaries
    n_term_end = tm_domains[0][0] - 1 if tm_domains else 0
    c_term_start = tm_domains[-1][1] + 1 if tm_domains else len(sequence)
    
    print(f"   N-terminus: Residues 1 to {n_term_end}")
    print(f"   C-terminus: Residues {c_term_start} to {len(sequence)}\n")
    
    # Motif 1: MAPK/ERK (Proline-directed S/T-P) - Downstream of Elf4 stress network
    mapk_motifs = [m.start() + 1 for m in re.finditer(r'(?=[ST]P)', sequence)]
    
    print("   --- Putative MAPK/ERK Substrates (Motif: [S/T]P) ---")
    found_mapk = False
    for pos in mapk_motifs:
        if pos <= n_term_end:
            region = "N-terminus (Cytoplasmic)"
        elif pos >= c_term_start:
            region = "C-terminus (Cytoplasmic)"
        else:
            continue # Skip transmembrane or extracellular loops
        
        found_mapk = True
        context = sequence[max(0, pos-4):min(len(sequence), pos+3)]
        print(f"   Position {sequence[pos-1]}{pos:03d} | Region: {region:<25} | Context: {context}")
        
    if not found_mapk:
        print("   No accessible MAPK/ERK motifs found on the cytoplasmic termini.")

if __name__ == "__main__":
    analyze_ano6()