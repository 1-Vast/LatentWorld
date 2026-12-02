"""Direction-only test on a single capture day, with independent cell barcodes."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np
from scipy.sparse import csr_matrix
from time_adapter import fit_clock,forecast
from pancreas_source import check
ROOT=Path(__file__).resolve().parent
EDGES=[("Ngn3 low EP","Ngn3 high EP"),("Ngn3 high EP","Pre-endocrine")]+[
    ("Pre-endocrine",fate) for fate in ("Alpha","Beta","Delta","Epsilon")]


def ordered(scores,labels):
    values={}
    for first,second in EDGES:
        a,b=scores[labels==first],scores[labels==second]
        assert len(a)>0 and len(b)>0,(first,second)
        delta=b[:,None]-a
        values[first+" -> "+second]=float((delta>0).mean()+.5*(delta==0).mean())
    return dict(edges=values,macro=float(np.mean(list(values.values()))))


def main():
    path=ROOT/"inputs/pancreas.h5ad";assert check(path)
    with h5py.File(path) as f:
        obs=f["obs"][:];bar=obs["index"];labels=f["uns/clusters_categories"].asstr()[:][obs["clusters"]]
        tr=np.array([hashlib.sha256(v).digest()[0]%3!=0 for v in bar]);te=~tr
        def matrix(k):
            s=f["layers/"+k]
            return csr_matrix((s["data"][:],s["indices"][:],s["indptr"][:]),shape=s.attrs["h5sparse_shape"])
        s,u=matrix("spliced"),matrix("unspliced")
    # Same per-cell library denominator, including when orienting the unspliced residual.
    lib=np.asarray((s+u).sum(1)).ravel()
    common=np.flatnonzero((np.asarray((u[tr]>0).sum(0)).ravel()>=20)&(np.asarray((s[tr]>0).sum(0)).ravel()>=20))
    variance=np.asarray(s[tr][:,common].power(2).mean(0)-np.square(s[tr][:,common].mean(0))).ravel()
    cols=common[np.argsort(-variance,kind="stable")[:128]]
    s=s[:,cols].toarray().astype(float)*1e4/lib[:,None]
    u=u[:,cols].toarray().astype(float)*1e4/lib[:,None]
    gamma=(s[tr]*u[tr]).sum(0)/np.maximum(1e-10,(s[tr]**2).sum(0))
    z=np.log1p(s);v=(u-gamma*s)/(1+s)
    base=fit_clock(z[tr]);root=fit_clock(z[tr],root=z[tr&(labels=="Ngn3 low EP")])
    oriented=fit_clock(z[tr],direction_pairs=(z[tr],z[tr]+v[tr]))
    models={"anonymous":base,"root":root,"splicing":oriented}
    arr={};summary={}
    for k,m in models.items():
        res=forecast(m,z[te],24,"hour");assert res["future"] is None
        arr[k]=res["coordinate"];summary[k]=ordered(arr[k],labels[te])
        np.savez_compressed(ROOT/"weights"/("pancreas_"+k+".npz"),center=m.center,scale=m.scale,
                            axis=m.axis,lo=m.lo,hi=m.hi,oriented=m.oriented,cols=cols,gamma=gamma)
    arr["splicing_reverse"]=1-arr["splicing"];summary["splicing_reverse"]=ordered(arr["splicing_reverse"],labels[te])
    np.savez_compressed(ROOT/"predictions/pancreas.npz",barcode=bar[te].astype(str),label=labels[te].astype(str),**arr)
    persisted=np.load(ROOT/"predictions/pancreas.npz")
    for k in summary:
        assert ordered(persisted[k],persisted["label"])==summary[k]
    (ROOT/"pancreas.json").write_text(json.dumps(dict(train=int(tr.sum()),test=int(te.sum()),
            counts={k:int((labels[te]==k).sum()) for k in set(labels)},results=summary),indent=2))
    print({k:s["macro"] for k,s in summary.items()})


if __name__=="__main__":main()
