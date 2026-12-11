"""Retrieve the two published GSE140244 files with resumable transfer and hash validation."""
from pathlib import Path
import subprocess
import hashlib

GEO="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE140nnn/GSE140244/suppl/"
FILES={
    "counts.gz":("GSE140244_rnaseq_gene_counts.txt.gz","42b08f3fa46dc26a66f04cfe63453b7e50015e1244448936c6d84cbd7d0a1ae4"),
    "meta.gz":("GSE140244_rnaseq_meta_data.txt.gz","1ad1ef1b8cd86c6124700b0d3f82202096c5c9dfd1f285da41da6429d0685ff7")}

if __name__=="__main__":
    for dest,(filename,digest) in FILES.items():
        path=Path(dest)
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:
            continue
        subprocess.run(["curl","-fsSL","--retry","2","--max-time","600","-C","-","-o",str(path),GEO+filename],check=True)
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,filename
