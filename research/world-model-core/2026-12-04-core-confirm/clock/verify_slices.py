"""Preserve exactly the fully read matrix prefix and compare a fresh GEO stream."""
import gzip
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from subprocess import Popen, PIPE

from clock import read


def extract(stream):
    selected=[]
    started=False
    count=0
    for line in stream:
        selected.append(line)
        if started:
            count+=1
            if count==1024:
                break
        elif line.startswith(b'"ID_REF"'):
            started=True
    assert count==1024 and selected[-1].endswith(b'\n')
    return b"".join(selected)


def verify(series):
    file=next(p for p in (Path(series+".txt.gz"),Path(series+".part")) if p.exists())
    with gzip.open(file,"rb") as f:
        local=extract(f)
    with gzip.open(series+"-slice.gz","wb") as out:
        out.write(local)
    url=f"https://ftp.ncbi.nlm.nih.gov/geo/series/{series[:-3]}nnn/{series}/matrix/{series}_series_matrix.txt.gz"
    with Popen(["curl","-fsSL","--connect-timeout","15","--max-time","240",url],stdout=PIPE) as http:
        with gzip.GzipFile(fileobj=http.stdout) as source:
            fresh=extract(source)
        http.stdout.close()
    assert local==fresh
    x,*_=read(series)
    score=json.loads(Path(series+"-scores.json").read_text())
    assert hashlib.sha256(x.tobytes()).hexdigest()==score["matrix_slice_sha256"]
    return series,{"url":url,"source_rows":1024,"verified_source_prefix_sha256":hashlib.sha256(local).hexdigest(),
                   "uncompressed_bytes":len(local),"eligible_normalized_matrix_sha256":score["matrix_slice_sha256"]}


if __name__=="__main__":
    with ThreadPoolExecutor(max_workers=3) as pool:
        outcomes=dict(pool.map(verify,("GSE39445","GSE48113","GSE56931")))
    Path("slice-verification.json").write_text(json.dumps(outcomes,indent=2))
