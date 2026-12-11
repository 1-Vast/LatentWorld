"""Extract bounded, complete columns from public GNU gzip Matrix Market archives."""
import concurrent.futures as futures
import hashlib
import io
import json
import time
import zlib
from pathlib import Path

import numpy as np
import requests
from scipy import sparse

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "ranges"
GEO = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE190nnn/"
RNA = GEO+"GSE190147/suppl/GSE190147_scirnaseq_gene_matrix."
ATAC = GEO+"GSE190130/suppl/GSE190130_exp1_hrs{}_b1.peak_matrix."
AGES = ["04-08","08-12","12-16","16-20"]
MB = 1024**2


def fetch(job):
    name,url,size = job
    path = CACHE/name
    if not path.exists() or (name.endswith(".mtx") and path.stat().st_size < size):
        for attempt in range(4):
            try:
                with requests.get(url+f"?lcw_bytes={size}",headers={"Range":f"bytes=0-{size-1}"},
                                  stream=True,timeout=(14,45)) as r:
                    r.raise_for_status()
                    if r.status_code==206:
                        assert r.headers["Content-Range"].startswith("bytes 0-")
                    buf = bytearray()
                    for block in r.iter_content(131072):
                        buf.extend(block)
                        if len(buf)>=size:
                            break
                    path.write_bytes(bytes(buf[:size]))
                break
            except requests.RequestException:
                if attempt==3:
                    raise
                time.sleep(1+attempt)
    data = path.read_bytes()
    return {"file":name,"url":url,"range_limit":size,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}


def unpack(name):
    b = (CACHE/name).read_bytes()
    pieces = []
    while b:
        d = zlib.decompressobj(31)
        pieces.append(d.decompress(b))
        b = d.unused_data
    val = b"".join(pieces)
    return val[:val.rfind(b"\n")+1]


def matrix(key, n):
    text = unpack(key)
    f = io.BytesIO(text)
    size = f.readline()
    while size.startswith(b"%"):
        size = f.readline()
    rows = int(size.split()[0])
    # Public matrices are sparse and column-sorted. The start of column n+1 certifies completeness.
    stop = text.find(b" "+str(n+1).encode()+b" ",f.tell())
    assert stop!=-1, (key,n, "insufficient prefix")
    until = text.rfind(b"\n",0,stop)
    coords = np.fromstring(text[f.tell():until].decode("ascii"),sep=" ",dtype=np.int32).reshape(-1,3)
    ri,ci,values = coords.T
    assert np.all(np.diff(ci)>=0) and ci[0]==1 and ci[-1]==n
    return sparse.csr_matrix((values,(ci-1,ri-1)),shape=(n,rows))


def main():
    CACHE.mkdir(exist_ok=True)
    jobs = [("rna.mtx",RNA+"mtx.gz",24*MB),("rna.cols",RNA+"columns.txt.gz",MB),
            ("rna.genes",RNA+"rows.txt.gz",MB),("dm6.refgene","https://hgdownload.soe.ucsc.edu/goldenPath/dm6/database/refGene.txt.gz",3*MB)]
    for age in AGES[:3]:
        url = ATAC.format(age)
        jobs.extend([(age+".mtx",url+"mtx.gz",7*MB),(age+".peaks",url+"rows.txt.gz",MB)])
    with futures.ThreadPoolExecutor(5) as ex:
        receipts = list(ex.map(fetch,jobs))
    (ROOT/"sources.json").write_text(json.dumps(receipts,indent=2))
    r = matrix("rna.mtx",12000)
    genes = np.array(unpack("rna.genes").decode().splitlines())
    assert len(genes)==r.shape[1]
    meta = [ln.split("\t") for ln in unpack("rna.cols").decode().splitlines()[1:12001]]
    assert len(meta)==12000 and len(set(m[0] for m in meta))==len(meta)
    lib = np.array([m[1] for m in meta])
    age = np.array([m[4].replace("hrs_","").replace("_","-") for m in meta])
    depth = np.asarray(r.sum(1)).ravel()
    # Official RNA metadata stores total UMIs per column; this guards row/column alignment.
    assert np.array_equal(depth,np.array([int(m[2]) for m in meta]))
    ref = {}
    for line in unpack("dm6.refgene").decode().splitlines():
        v=line.split("\t")
        tss = int(v[4]) if v[3]=="+" else int(v[5])-1
        ref.setdefault(v[12],set()).add((v[2],tss))
    peaks = [unpack(a+".peaks").decode().splitlines() for a in AGES[:3]]
    assert all(c==peaks[0] for c in peaks)
    positions = {}
    for i,peak in enumerate(peaks[0]):
        chrom,lo,hi = peak.rsplit("_",2)
        positions.setdefault(chrom,[]).append(((int(lo)+int(hi))//2,i))
    positions = {c:np.array(sorted(v)) for c,v in positions.items()}
    def nearby(name):
        ids=set()
        for chrom,item in ref.get(name,[]):
            if chrom not in positions:
                continue
            tab=positions[chrom]
            l=np.searchsorted(tab[:,0],item-2000)
            h=np.searchsorted(tab[:,0],item+2000,side="right")
            ids.update(tab[l:h,1].tolist())
        return sorted(ids)
    fit=(lib=="exp1")&np.isin(age,AGES[:3])
    scaled=r.multiply(1e4/np.maximum(depth[:,None],1)).tocsr()
    scaled.data=np.log1p(scaled.data)
    sub=scaled[fit]
    var=(sub.power(2).mean(0)-np.square(sub.mean(0))).A1
    selected,edges=[],[]
    for i in np.argsort(-var,kind="stable"):
        hit=nearby(genes[i])
        if hit:
            selected.append(i);edges.append(hit)
        if len(selected)==96:
            break
    assert len(selected)==96
    mapping=sparse.csr_matrix(([1.]*sum(map(len,edges)),([j for v in edges for j in v],
                              [i for i,v in enumerate(edges) for _ in v])),shape=(len(peaks[0]),len(edges)))
    atac=[]
    for a in AGES[:3]:
        ac=matrix(a+".mtx",64)
        assert ac.shape[1]==mapping.shape[0]
        atac.append(np.log1p(1e4*(ac@mapping).toarray()/np.maximum(ac.sum(1).A,1)))
    keep=np.isin(age,AGES)&np.isin(lib,["exp1","exp3","exp10"])
    counts={g:{a:int(((lib==g)&(age==a)).sum()) for a in AGES} for g in ["exp1","exp3","exp10"]}
    summary={"rna_counts":counts,"chromatin_nuclei_per_window":64,"chromatin_windows":AGES[:3],
             "genes":len(selected),"edges":int(mapping.nnz),"selected_peaks":int(np.unique(mapping.nonzero()[0]).size),
             "rna_archive_prefix_columns":12000}
    np.savez_compressed(ROOT/"fly.npz",x=scaled[keep][:,selected].toarray(),lib=lib[keep],age=age[keep],
        rna_barcode=np.array([m[0] for m in meta])[keep],a=np.array(atac),genes=genes[selected],
        degree=np.array(list(map(len,edges))),ages=AGES)
    (ROOT/"panel.json").write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)


if __name__=="__main__":
    main()
