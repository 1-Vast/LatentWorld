"""Read matched RNA/ATAC nuclei from bounded ranges of the GSE305370 H5MU files."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import re
import sys

import h5py
import numpy as np

parent = Path(__file__).resolve().parents[3] / "2026-12-02-three-tests"
sys.path.insert(0, str(parent))
from multiome_panel import read_rows
from multiome_read import RangedFile

DONORS = (13176, 27678, 31800, 32606)
DAYS = (2, 3, 4, 7, 10)


def extract(item):
    donor,day,folder=item
    out=folder/f"{donor}-{day}.npz"
    if out.is_file(): return
    with RangedFile(donor,day) as reader,h5py.File(reader) as f:
        r,a=f["mod/rna"],f["mod/atac"]
        rn=r["obs/_index"].asstr()[:384]
        an=a["obs/_index"].asstr()[:384]
        assert len(set(an))==len(an) and len(set(rn))==len(rn)
        amap={s:i for i,s in enumerate(an)}
        rr=np.array([i for i,s in enumerate(rn) if s in amap][:96])
        assert len(rr)==96, (donor,day,len(rr))
        ar=np.array([amap[rn[i]] for i in rr])
        assert np.array_equal(an[ar],rn[rr])
        x=read_rows(r["raw/X"],0,int(max(rr))+1)[rr].toarray()
        aa=read_rows(a["layers/binarized"],0,int(max(ar))+1)[ar].tocoo()
        assert np.all(aa.data==1) and (x>=0).all() and np.array_equal(x,np.rint(x))
        peak=a["var/_index"].asstr()[:]
        chrs={str(k):k-1 for k in range(1,23)}|{"X":22,"Y":23}
        def region(s):
            m=re.fullmatch(r"chr(\w+):(\d+)-(\d+)",s)
            return 64*chrs[m[1]]+(int(m[2])+int(m[3]))//10000000 if m and m[1] in chrs else -1
        indices=np.array([region(s) for s in peak])[aa.col]
        keep=(indices>=0)&(indices<1536)
        atac=np.bincount(aa.row[keep]*1536+indices[keep],minlength=96*1536).reshape(96,1536)
        assert (atac.sum(1)>0).all() and (x.sum(1)>0).all()
        genes=r["raw/var/gene_ids"].asstr()[:].astype(str)
        assert len(set(genes))==len(genes)
        tmp=out.with_suffix(".part.npz")
        np.savez_compressed(tmp,x=np.log1p(10000*x.astype(float)/x.sum(1,keepdims=True)).astype('f4'),
                            a=np.log1p(10000*atac/atac.sum(1,keepdims=True)).astype('f4'),genes=genes,
                            barcode=rn[rr].astype(str),rna_index=rr,atac_index=ar,source=reader.url,
                            transferred=reader.transferred,archive_bytes=reader.size)
        tmp.replace(out)
        print(donor,day,len(rr),reader.transferred,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--workers",type=int,default=4)
    args=p.parse_args()
    args.folder.mkdir(parents=True,exist_ok=True)
    jobs=[(d,t,args.folder) for t in DAYS for d in DONORS if (d,t)!=(27678,4)]
    with ProcessPoolExecutor(args.workers) as pool:
        for _ in pool.map(extract,jobs): pass
