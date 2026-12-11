"""Compare equal-time, paired RNA branch differences of independent held-out clone IDs."""
import json
from pathlib import Path

import numpy as np
from codec import fit

ROOT=Path(__file__).resolve().parent


def main():
    with np.load(ROOT/"larry.npz") as f:
        x,n,split,clones=(f[k] for k in ("x","count","split","clone"))
    trained=split=="train"
    def regression(i,j,lam):
        ids=trained & (n[:,i]>0) & (n[:,j]>0)
        return fit(x[ids,i],x[ids,j],lam)
    matched=(n[:,[0,3,4]]>0).all(1)
    full=(n>0).all(1)
    options=(.1,1.,10.)
    def methods(lam,mask):
        ids=np.where(mask)[0]
        src=x[ids,0]
        pred_mid=[regression(0,k,lam)(src) for k in (1,2)]
        tail=[regression(k,k+2,lam) for k in (1,2)]
        direct=np.stack([regression(0,k,lam)(src) for k in (3,4)],axis=1)
        mean=np.stack([x[trained&(n[:,k]>0),k].mean(0) for k in (3,4)])
        def after(mid):
            return np.stack([m(q) for m,q in zip(tail,mid)],1)
        mid=np.stack(pred_mid,1)
        other=np.roll(np.arange(len(ids)),1)
        out=dict(zero=np.stack((src,src),1), mean=np.broadcast_to(mean,direct.shape),
                 direct=direct, open=after(pred_mid), exchanged=after([z[other] for z in pred_mid]),
                 exchanged_change=after([src+(z-src)[other] for z in pred_mid]),
                 exchanged_action=np.stack([tail[1](mid[:,0]),tail[0](mid[:,1])],1))
        # Fit a single direct branch contrast using exactly the clones with both endpoints.
        same=trained&matched
        out["direct_paired_contrast"]=np.stack([fit(x[same,0],x[same,3]-x[same,4],lam)(src),np.zeros_like(src)],1)
        if np.all(full[ids]):
            out["restart"]=after([x[ids,k] for k in (1,2)])
            out["restart_other"]=after([x[ids[other],k] for k in (1,2)])
        return out
    def contrast(y):
        return y[:,0]-y[:,1]
    def rmse(p,y):
        return np.sqrt(np.mean((p-y)**2,axis=-1))
    dev=matched&(split=="dev")
    test=matched&(split=="test")
    ds={}
    for lam in options:
        preds=methods(lam,dev)
        ds[lam]={k:float(rmse(contrast(p),contrast(x[dev,3:5])).mean()) for k,p in preds.items()}
    chosen={k:min(options,key=lambda a:ds[a][k]) for k in ("direct","direct_paired_contrast","open")}
    scores={};arrays={}
    for tag,mask in (("paired",test),("complete",test&full)):
        assert mask.sum()>=2
        truth=x[mask,3:5]
        pred=methods(chosen["open"],mask)
        for k in ("direct","direct_paired_contrast"):
            pred[k]=methods(chosen[k],mask)[k]
        scores[tag]={}
        arrays[tag+"_truth"]=truth
        arrays[tag+"_clone"]=clones[mask]
        for k,p in pred.items():
            scores[tag][k]=dict(delta=rmse(contrast(p),contrast(truth)).tolist(),
                end=None if k=="direct_paired_contrast" else rmse(p,truth).mean(1).tolist())
            arrays[tag+"_p_"+k]=p
    d=dict(chosen=chosen,development=ds,results=scores,
           training_edges={f"{i}_{j}":int((trained&(n[:,i]>0)&(n[:,j]>0)).sum())
                           for i,j in ((0,1),(0,2),(1,3),(2,4),(0,3),(0,4))})
    (ROOT/"clones.json").write_text(json.dumps(d,indent=2))
    np.savez_compressed(ROOT/"clones-pred.npz",**arrays)
    print("clones",chosen,{g:{k:round(float(np.mean(s["delta"])),5) for k,s in row.items()} for g,row in scores.items()})


if __name__=="__main__":
    main()
