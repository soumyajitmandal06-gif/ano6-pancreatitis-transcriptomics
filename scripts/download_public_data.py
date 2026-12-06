import hashlib, json, os, urllib.request

os.makedirs("data_raw", exist_ok=True)

TARGETS = [
    ("GSE109227_series_matrix.txt.gz", "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE109nnn/GSE109227/matrix/GSE109227_series_matrix.txt.gz"),
    ("GSE65146_series_matrix.txt.gz",  "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE65nnn/GSE65146/matrix/GSE65146_series_matrix.txt.gz"),
    ("GSE3644_series_matrix.txt.gz",   "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE3nnn/GSE3644/matrix/GSE3644_series_matrix.txt.gz"),
    ("GPL6246.annot.gz",               "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL6nnn/GPL6246/annot/GPL6246.annot.gz"),
    ("GPL339.annot.gz",                "https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPLnnn/GPL339/annot/GPL339.annot.gz"),
]

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()

for fname, url in TARGETS:
    out = os.path.join("data_raw", fname)
    if not os.path.exists(out):
        print(f"Downloading {fname}...")
        urllib.request.urlretrieve(url, out)
    print(f"{fname:35s} | {os.path.getsize(out)/1024:8.1f} KB | SHA256: {sha256_file(out)[:16]}...")

# Live AlphaFold v6 PDB for canonical murine Ano6 (Q6P9J9)
pdb_out = os.path.join("data_raw", "AF-Q6P9J9-F1.pdb")
if not os.path.exists(pdb_out):
    req = urllib.request.Request("https://alphafold.ebi.ac.uk/api/prediction/Q6P9J9", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        entry = json.loads(resp.read().decode("utf-8"))[0]
    urllib.request.urlretrieve(entry["pdbUrl"], pdb_out)
print(f"{'AF-Q6P9J9-F1.pdb':35s} | {os.path.getsize(pdb_out)/1024:8.1f} KB | SHA256: {sha256_file(pdb_out)[:16]}...")
