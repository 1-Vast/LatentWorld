"""Audit transferred preset at identical single- and two-descendant marginals."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,"/root/autodl-tmp/lcw_clone_concordance.H7I4lZ9r")
import forecast as fc
import triples


def check(root, day):
    folder=root/f"d{day}-testing"
    fc.ROOT=folder
    records=[]
    order=[]
    swapped={"pairs":[],"triples":[]}
    max2=0.
    for file in sorted(folder.glob(f"Biddy-D{day}-fold?-triple.npz")):
        pref=file.name[:-len("-triple.npz")]
        tp=np.load(file)
        x,y,split,ids,_=fc.load(pref)
        ys=y[split=="train"]
        p=tp["p"]
        pp=np.load(folder/(pref+"-pred.npz"))
        fixed_pair=fc.covariance_model(pp["p"],ys,.25,.2,False)
        swapped["pairs"].extend(np.mean([fc.loss(pp["y"],np.roll(fixed_pair,j,axis=0))
                                          for j in range(1,len(fixed_pair))],axis=0).tolist())
        w,law=triples.templates(ys,.25,.2)
        cloud=triples.scaled(p,w,law)
        swapped["triples"].extend(np.mean([fc.loss(tp["y"],np.roll(cloud,j,axis=0))
                                           for j in range(1,len(cloud))],axis=0).tolist())
        two=fc.covariance_model(p,ys,.25,.2,False)
        mx=np.stack([triples.maxent(z) for z in two])
        max2=max(max2,float(np.abs(cloud.sum(-1)-two).max()),float(np.abs(mx.sum(-1)-two).max()))
        records.extend(fc.loss(tp["y"],mx).tolist())
        order.extend(tp["group"].tolist())
    s={}
    for kind in ("pairs","triples"):
        arr=np.load(folder/f"per-{kind}.npz")
        cand=arr["CellTag fixed cloud"]
        methods={k:arr[k] for k in arr.files if k!="group"}
        methods["fixed swapped origin"]=np.array(swapped[kind])
        if kind=="triples":
            assert list(arr["group"])==order
            methods["maxent fixed pair"]=np.array(records)
        ids=arr["group"]
        rng=np.random.default_rng(883).integers(len(ids),size=(10000,len(ids)))
        metrics={}
        for name,alt in methods.items():
            diff=cand-alt
            metrics[name]={"nll":float(alt.mean()),"delta":float(diff.mean()),"fixed_better":int((diff<0).sum()),
                           "fixed_tied":int((np.abs(diff)<1e-12).sum()),
                           "ci":np.quantile(diff[rng].mean(1),[.025,.975]).tolist()}
        s[kind]={"n":len(ids),"models":metrics}
    assert max2<1e-5
    s["maximum_pair_marginal_difference"]=max2
    return s


if __name__=="__main__":
    base=Path("biddy").absolute()
    out={str(day):check(base,day) for day in (9,12)}
    (base/"fixed-audit.json").write_text(json.dumps(out,indent=2)+"\n")
