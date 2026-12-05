"""Stronger direct ranking controls, including a scalar magnitude and independent measured RNA wells."""
import json
import warnings
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesRegressor
from rdkit.Chem import Descriptors
from panel import BASE,parent
from screen import Screen,choice,state_kernel,ridge

def describe(d):
    records=json.loads((BASE/"chemistry.json").read_text());cache={}
    for r in records:
        mol=parent(r["smiles"])
        descriptors=[]
        for _,fn in Descriptors.descList:
            try: v=float(fn(mol))
            except (ZeroDivisionError,RuntimeError,ValueError):v=np.nan
            descriptors.append(v if np.isfinite(v) else np.nan)
        cache[r["key"]]=descriptors
    return np.array([cache[k] for k in d["drug"]])

def rep_pair(d):
    a=np.load(BASE/"panel.npz");lab=a["labels"];out=[]
    for c,k in zip(d["cell"],d["drug"]):
        ids=(lab[:,0]==c)&(a["drug"]==k)&(lab[:,3].astype(float)==24)&(lab[:,5].astype(float)==1000)
        out.append([np.mean(a["target"][ids&(lab[:,1]==rep)]-a["source"][ids&(lab[:,1]==rep)],0)
                    if np.any(ids&(lab[:,1]==rep)) else np.full(a["source"].shape[1],np.nan) for rep in ("rep1","rep2")])
    return np.array(out)

def extrapolate(A,y,tr,te):
    mu=np.nanmedian(A[tr],axis=0);valid=np.isfinite(mu)&(np.nanstd(A[tr],axis=0)>1e-8)
    B=np.where(np.isfinite(A[:,valid]),A[:,valid],mu[valid]);out={}
    scale=np.maximum(B[tr].std(0),.01);T=np.clip((B-B[tr].mean(0))/scale,-6,6)
    sk,sv=state_kernel(T[tr],T[te])
    for a in (.1,1.,10.):out["rbf "+str(a)]=ridge(sk,sv,y[tr],a)
    # Forest paths depend on feature values, not their units. Identical seeds and budgets in both readout settings.
    for leaf in (1,3,6):
        for frac in (.1,.5,1.):
            model=ExtraTreesRegressor(n_estimators=48,min_samples_leaf=leaf,max_features=frac,random_state=712,n_jobs=1)
            model.fit(B[tr],y[tr]);out["trees "+str(leaf)+"/"+str(frac)]=model.predict(B[te])
    return out

def main():
    d=dict(np.load("screen.npz"));ds=describe(d);X=np.column_stack([ds,d["fp"],d["mo"],d["rna0"]]);sc=Screen(d)
    rep=rep_pair(d);complete=np.isfinite(rep).all(axis=(1,2));full={};report={};winners={}
    for config in ("held scaffold","held scaffold and cell"):
        records=defaultdict(list);winners[config]={}
        for f in np.unique(d["fold"]):
            for cell in np.unique(d["cell"]):
                key=str(f)+"/"+cell
                tr=np.flatnonzero((d["fold"]!=f)&((d["cell"]!=cell) if config=="held scaffold and cell" else True))
                te=np.flatnonzero((d["fold"]==f)&(d["cell"]==cell));winners[config][key]={}
                vals={}
                for tag,B in (("rich chemical direct",X),("rich direct with measured RNA",np.column_stack([X,d["delta"]]))):
                    cv=defaultdict(list)
                    for g in np.unique(d["fold"][tr]):
                        fit=tr[d["fold"][tr]!=g];dev=tr[d["fold"][tr]==g]
                        bank=extrapolate(B,d["y"],fit,dev)
                        for c in np.unique(d["cell"][dev]):
                            flag=d["cell"][dev]==c
                            for label,p in bank.items():
                                v=choice(d["y"][dev][flag],p[flag]);cv[label].append(v[[0,1,3]])
                    best=min(cv,key=lambda k:tuple(np.mean(cv[k],axis=0)))
                    vals[tag]=extrapolate(B,d["y"],tr,te)[best];winners[config][key][tag]=best
                for tag in ("predicted RNA","observed RNA"):
                    p=sc.choose(tr,tag,cell)
                    sv=np.stack([sc.predictions(tr,te,tag,*p,np.roll(np.arange(len(te)),i)) for i in range(1,len(te))])
                    records[tag+" swap"].append((cell,np.mean([choice(d["y"][te],s) for s in sv],axis=0)))
                    full[config+"/"+key+"/"+tag+" swap"]=sv
                    vals[tag+" skip"]=sc.predictions(tr,te,tag,*p,"skip")
                vals["measured response magnitude"]=-np.sqrt(np.mean(d["delta"][te]**2,axis=1))
                # Assess untreated-to-treated signal across distinct replicate wells when both are recorded.
                rt=tr[complete[tr]];et=te[complete[te]]
                if len(et)>=3:
                    pr=sc.choose(rt,"observed RNA",cell)
                    for a,b in ((0,1),(1,0)):
                        delta=d["delta"].copy();delta[rt]=rep[rt,a];delta[et]=rep[et,b]
                        obj=Screen(dict(d,delta=delta))
                        val=obj.predictions(rt,et,"observed RNA",*pr)
                        tag="cross-replicate "+str(a+1)+"→"+str(b+1)
                        records[tag].append((cell,choice(d["y"][et],val)));full[config+"/"+key+"/"+tag]=val
                        full[config+"/"+key+"/cross-index"]=et
                for tag,v in vals.items():
                    records[tag].append((cell,choice(d["y"][te],v)));full[config+"/"+key+"/"+tag]=v
                full[config+"/"+key+"/index"]=te
        report[config]={k:dict(mean=np.mean([r for c,r in lst],0).tolist(),by_cell={c:np.mean([r for cc,r in lst if cc==c],0).tolist() for c in np.unique(d["cell"])}) for k,lst in records.items()}
    Path("strong-results.json").write_text(json.dumps(dict(scores=report,winners=winners,eligible_repeat_pairs=int(complete.sum())),indent=2))
    np.savez_compressed("strong-predictions.npz",**full)

if __name__=="__main__":
    warnings.filterwarnings("ignore",category=RuntimeWarning)
    main()
