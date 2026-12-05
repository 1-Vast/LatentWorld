"""Extract disjoint RNA/ATAC nuclei per donor-day from public H5MU sources."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import h5py
import numpy as np
from scipy.sparse import csr_matrix
from multiome_read import RangedFile

ROOT=Path(__file__).resolve().parent
DONORS=(13176,27678,31800,32606)
DAYS=(2,3,7)


def read_rows(group,lo,hi):
    assert group.attrs["encoding-type"]=="csr_matrix"
    ptr=group["indptr"][lo:hi+1].astype("int64")
    a,b=map(int,(ptr[0],ptr[-1]))
    return csr_matrix((group["data"][a:b],group["indices"][a:b],ptr-a),
                      shape=(hi-lo,int(group.attrs["shape"][1])))


def sample(key):
    donor,day=key
    out=ROOT/"multiome-source"/f"{donor}-{day}.npz"
    if out.exists():return
    with RangedFile(donor,day) as reader,h5py.File(reader) as f:
        r,a=f["mod/rna"],f["mod/atac"]
        rbar=r["obs/_index"].asstr()[:96]
        abar=a["obs/_index"].asstr()[96:192]
        assert len(set(rbar)&set(abar))==0 and len(rbar)==len(abar)==96
        rna=read_rows(r["raw/X"],0,96).toarray()
        assert np.allclose(rna,np.round(rna)) and rna.min()>=0
        genes=r["raw/var/gene_ids"].asstr()[:]
        peaks=a["var/_index"].asstr()[:]
        atac=read_rows(a["layers/binarized"],96,192).tocoo()
        assert np.all(atac.data==1)
        # Fixed nonoverlapping 5 Mb bins on standard human chromosomes.
        chrs={str(k):k-1 for k in range(1,23)}|{"X":22,"Y":23}
        def bin_id(peak):
            m=re.fullmatch(r"chr(\w+):(\d+)-(\d+)",peak)
            if not m or m[1] not in chrs:return -1
            return 64*chrs[m[1]]+(int(m[2])+int(m[3]))//10000000
        ids=np.array([bin_id(s) for s in peaks])
        loc=ids[atac.col];ok=(loc>=0)&(loc<1536)
        bins=np.bincount(atac.row[ok]*1536+loc[ok],weights=atac.data[ok],minlength=96*1536).reshape(96,1536)
        assert bins.sum()>0 and np.all(bins.sum(1)>0) and np.all(rna.sum(1)>0)
        values=np.log1p(rna*1e4/rna.sum(1,keepdims=True))
        accessibility=np.log1p(bins*1e4/bins.sum(1,keepdims=True)).astype("f4")
        np.savez_compressed(out,x=values,a=accessibility,gene=genes.astype(str),rbar=rbar.astype(str),abar=abar.astype(str),
                            url=reader.url,total_bytes=reader.size,fetched_bytes=reader.transferred,
                            peak_count=len(peaks),assigned_fraction=atac.data[ok].sum()/atac.data.sum())
        print(donor,day,reader.transferred,flush=True)


def main():
    (ROOT/"multiome-source").mkdir(exist_ok=True)
    keys=[(d,t) for d in DONORS for t in DAYS]
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(sample,keys))
    meta=[]; all_genes=None
    for d,t in keys:
        path=ROOT/"multiome-source"/f"{d}-{t}.npz"
        with np.load(path) as f:
            genes=f["gene"]
            assert len(set(genes))==len(genes)
            all_genes=set(genes) if all_genes is None else all_genes.intersection(genes)
            meta.append(dict(donor=d,day=t,url=str(f["url"]),bytes_read=int(f["fetched_bytes"]),peak_count=int(f["peak_count"]),
                             assigned_fraction=float(f["assigned_fraction"]),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    genes=sorted(all_genes)
    xs=[];ats=[]
    for d,t in keys:
        with np.load(ROOT/"multiome-source"/f"{d}-{t}.npz") as f:
            order={v:i for i,v in enumerate(f["gene"])}
            xs.append(f["x"][:,[order[g] for g in genes]])
            ats.append(f["a"])
    np.savez_compressed(ROOT/"multiome.npz",x=np.stack(xs).reshape(4,3,96,-1),a=np.stack(ats).reshape(4,3,96,-1),
                        gene=genes,days=DAYS,donor=DONORS)
    (ROOT/"multiome-source.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    main()
