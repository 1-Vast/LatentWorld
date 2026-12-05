"""Fit group-tuned direct models to check whether ensembling alone explains the codec result."""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent


def ridge(x,y,q,lam):
    center=x.mean(0); scale=np.maximum(.03,x.std(0))
    z=(x-center)/scale
    return y.mean(0)+(q-center)/scale@np.linalg.solve(z.T@z+len(x)*lam*np.eye(x.shape[1]),z.T@(y-y.mean(0)))


def main():
    arch=np.load(ROOT/"development-panels.npz")
    out={};stored={}
    with np.load(ROOT/"codec-pred.npz") as p:
        for name in ("Cuomo","Jerber"):
            prefix=name+"_19_"
            role=arch[name+"_split"];train=role=="train";test=role=="test"
            d=arch[name+"_donor"][train]
            fold=np.array([int.from_bytes(hashlib.sha256(v.encode()).digest()[:2],"big")%3 for v in d])
            x=arch[name+"_x"].astype(float)
            pairs=p[prefix+"pairs"]
            one=pairs[:,1]-pairs[:,0]==1
            free=pairs[:,0]==0
            truth=p[prefix+"truth"]; groups=p[prefix+"group"]
            pred={}
            for key in ("direct_end","direct_change"):
                v=[]
                for i,j in pairs:
                    src=x[train,i]; target=x[train,j]-(src if key=="direct_change" else 0)
                    def loss(lam):
                        return np.mean([np.mean((ridge(src[fold!=g],target[fold!=g],src[fold==g],lam)-target[fold==g])**2) for g in np.unique(fold)])
                    best=min((.03,.3,3.,30.),key=loss)
                    v.append(ridge(src,target,x[test,i],best)+(x[test,i] if key=="direct_change" else 0))
                pred[key]=np.stack(v,axis=1)
            pred["two_direct"]=(pred["direct_end"]+pred["direct_change"])/2
            pred["fixed_R10"]=np.mean([p[f"{name}_{s}_R10"] for s in (19,43)],axis=0)
            pred["R3_plus_tuned_change"]=(np.mean([p[f"{name}_{s}_R3"] for s in (19,43)],axis=0)+pred["direct_change"])/2
            result={}
            for key,v in pred.items():
                e=np.linalg.norm(v-truth,axis=-1)/np.sqrt(v.shape[-1])
                a=np.stack([e[groups==g].mean(0) for g in np.unique(groups)])
                result[key]=dict(score=float((a[:,one].mean()+a[:,free].mean())/2),groups=((a[:,one].mean(1)+a[:,free].mean(1))/2).tolist())
                stored[name+"_"+key]=v
            out[name]=result
    (ROOT/"direct_control.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(ROOT/"direct-control-pred.npz",**stored)
    print({n:{k:round(v["score"],5) for k,v in z.items()} for n,z in out.items()})


if __name__=="__main__":main()
