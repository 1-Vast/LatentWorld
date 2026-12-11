"""New compounds get one reference-cell RNA signature; rank them in independent target-cell viability assays."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from panel import BASE
from screen import Screen,choice,state_kernel,ridge

def run():
    d=dict(np.load("screen.npz"));raw=np.load(BASE/"panel.npz");lab=raw["labels"];source={}
    for k in np.unique(d["drug"]):
        ids=(raw["drug"]==k)&(lab[:,0]=="K562")&(lab[:,3].astype(float)==24)&(lab[:,5].astype(float)==1000)
        if ids.any():
            rep=lab[ids,1];v=raw["target"][ids]-raw["source"][ids]
            source[k]=np.mean([v[rep==r].mean(0) for r in np.unique(rep)],0)
    ok=np.isin(d["drug"],list(source));d={k:a[ok] for k,a in d.items()};z=np.stack([source[k] for k in d["drug"]])
    obj=Screen(d);C=(obj.fp+obj.mo)/2;C=C*(.5+.5*obj.cell);F=d["fold"]
    def predict(tr,te,method,params,shift=None):
        lam,mix=params;probe=z[te].copy()
        if isinstance(shift,int):probe=np.roll(probe,shift,axis=0)
        if shift=="skip":probe[:]=np.mean(z[tr],axis=0)
        kk,vv=C[np.ix_(tr,tr)],C[np.ix_(te,tr)];ak,av=state_kernel(z[tr],probe)
        if method=="reference direct":K,V=ak,av
        elif method=="reference and structure direct":K,V=(1-mix)*ak+mix*kk,(1-mix)*av+mix*vv
        else:
            # Same train-only state transfer learned from the measured, matched perturbation residuals.
            ka=(1-mix)*ak+mix*kk;va=(1-mix)*av+mix*vv
            vhat=ridge(ka,va,d["delta"][tr],1.)
            uhat=np.empty_like(d["delta"][tr])
            for f in np.unique(F[tr]):
                hold=F[tr]==f;fit=~hold
                uhat[hold]=ridge(ka[np.ix_(fit,fit)],ka[np.ix_(hold,fit)],d["delta"][tr][fit],1.)
            K,V=state_kernel(uhat,vhat)
        return ridge(K,V,d["y"][tr],lam)
    models=["reference direct","reference and structure direct","transferred target state"]
    params=[(a,b) for a in (.1,1.,10.,50.) for b in (0.,.25,.5)];scores={};allpred={};configs={}
    for name in ("held scaffold","held scaffold and cell"):
        records=defaultdict(list);configs[name]={}
        for f in np.unique(F):
            for c in np.unique(d["cell"]):
                tr=np.flatnonzero((F!=f)&((d["cell"]!=c) if name=="held scaffold and cell" else True))
                te=np.flatnonzero((F==f)&(d["cell"]==c));key=str(f)+"/"+c
                allpred[name+"/"+key+"/drug"]=d["drug"][te];allpred[name+"/"+key+"/gold"]=d["y"][te];configs[name][key]={}
                pr=-np.sqrt(np.mean(z[te]**2,1))
                records["reference magnitude"].append((c,choice(d["y"][te],pr)));allpred[name+"/"+key+"/reference magnitude"]=pr
                for method in models:
                    cv={p:[] for p in params}
                    for g in np.unique(F[tr]):
                        fit=tr[F[tr]!=g];dev=tr[F[tr]==g]
                        for cc in np.unique(d["cell"][dev]):
                            rr=dev[d["cell"][dev]==cc]
                            for p in params:
                                v=choice(d["y"][rr],predict(fit,rr,method,p));cv[p].append(v[[0,1,3]])
                    p=min(params,key=lambda k:tuple(np.mean(cv[k],0)));configs[name][key][method]=p
                    for aux in ("own","skip","swap"):
                        pref=method+" "+aux
                        pred=np.stack([predict(tr,te,method,p,j) for j in (range(1,len(te)) if aux=="swap" else ["skip" if aux=="skip" else None])])
                        records[pref].append((c,np.mean([choice(d["y"][te],s) for s in pred],axis=0)))
                        allpred[name+"/"+key+"/"+pref]=pred
        scores[name]={m:dict(average=np.mean([a for c,a in rr],axis=0).tolist(),
            by_cell={k:np.mean([a for c,a in rr if c==k],axis=0).tolist() for k in np.unique(d["cell"])}) for m,rr in records.items()}
    out=dict(source="K562 reporter",matching_drugs=len(np.unique(d["drug"])),physical_target_backgrounds=np.unique(d["cell"]).tolist(),scores=scores,inner=configs)
    Path("reference-results.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed("reference-predictions.npz",**allpred)
    print(len(source),{k:{n:round(v["average"][0],4) for n,v in p.items()} for k,p in scores.items()})

if __name__=="__main__":run()
