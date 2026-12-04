"""Retest risk memory above the previously selected, matched-data direct baseline."""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from experiment import DATA, RANKS, Study, Regressor, average, measure, correction


class Strong(Study):
    def __init__(self,data,a,kind,mode):
        super().__init__(data,a,kind)
        self.mode=mode

    def raw(self,tr,q):
        b,h,end=super().raw(tr,q)
        return (end if self.mode=="direct_raw" else b),h,end


def run(data,study,root):
    selected=json.loads((root/"primary"/(study+".json")).read_text())["folds"]
    selected_ranks,group={},{}
    g,don,y=data["culture"],data["donor"],data["full"][:,2]
    for f in range(5):
        _,mode,_,a,kind=selected[f]["selected"]["strong_direct"]
        assert mode in ("direct_raw","zero")
        tr,va,te=(data[f"{s}_{f}"] for s in ("train","val","test"))
        model=Strong(data,a,kind,mode)
        fit=model.prepare(tr,701+f)
        vb,vs,*_=model.channels(tr,va)
        b,s,measured,*_=model.channels(tr,te)
        prior=np.load(root/"primary"/f"{study}-{f}.npz")["strong_direct"]
        np.testing.assert_allclose(prior,b,atol=1e-8)
        result={"direct":b}
        indices={}
        extra={}
        for name in ("risk","robust","rrr","random"):
            ranks=[average(measure(vb+vs@correction(fit,name,r),y[va],g[va])) for r in RANKS]
            r=RANKS[np.argmin(ranks)]
            p=correction(fit,name,r)
            result[name]=b+s@p
            result[name+"_measured"]=b+measured@p
            indices[name]=[r,min(fit["basis"][name].shape[1],r)]
            for suffix,signal in (("swap",s),("measured_swap",measured)):
                sq=[]
                for i in range(len(te)):
                    peers=(g[te]==g[te[i]]) & (don[te]!=don[te[i]])
                    sq.append(np.mean((b[i]+signal[peers]@p-y[te[i]])**2))
                extra[name+"_"+suffix]=np.asarray(sq)
        res={n:measure(v,y[te],g[te]) for n,v in result.items()}
        for name,sq in extra.items():
            res[name]={str(c):float(np.sqrt(sq[g[te]==c].mean())) for c in np.unique(g[te])}
        for n,v in res.items():
            group.setdefault(n,{}).update(v)
        selected_ranks[f]=indices
        np.savez_compressed(root/"strong"/f"{study}-{f}.npz",**result,**extra,truth=y[te],test=te,groups=g[te])
        with (root/"strong"/f"{study}-{f}-weights.pkl").open("wb") as fn:
            pickle.dump((fit,indices,mode),fn)
    return dict(groups=group,selected=selected_ranks,scores={n:average(v) for n,v in group.items()})


if __name__=="__main__":
    folder=Path(sys.argv[1])
    (folder/"strong").mkdir(exist_ok=True)
    for study in ("cuomo","jerber"):
        result=run(dict(np.load(DATA/(study+".npz"))),study,folder)
        (folder/"strong"/(study+".json")).write_text(json.dumps(result,indent=2,allow_nan=False))
        print(study,result["scores"],flush=True)
