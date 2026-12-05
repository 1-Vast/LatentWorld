"""Independent chemical-scaffold and biological background holdout using author-aligned GDSC IC50."""
import hashlib
import json
from pathlib import Path
import warnings
from collections import defaultdict
import numpy as np
import pandas as pd
from panel import parent,chem,assignment
from screen import tanimoto,state_kernel,ridge

G=Path("/root/autodl-tmp/lcw_menu50_20261203.uE2PHH")

def load_data():
    bank=np.load(G/"gdsc.npz")
    keys=[int(s.split(":")[1]) for s in bank["acts"]]
    d=pd.read_csv("drugs.csv",encoding="latin1").set_index("drug_id")
    smiles=dict(pd.read_csv("smiles.txt",sep="\t",header=None,dtype=str).values)
    structs={};idx=defaultdict(list);moas=defaultdict(set)
    for i,k in enumerate(keys):
        if k not in d.index:continue
        row=d.loc[k]
        cid=str(row["PubCHEM"]).strip()
        if cid not in smiles:continue
        mol=parent(smiles[cid])
        if mol is None:continue
        name,sc,fp=chem(mol);structs[name]=(sc,fp)
        idx[name].append(i);moas[name].add(str(row["Target pathway"]))
    key=np.array(sorted(structs));sf=np.array([structs[k][0] for k in key])
    cols=sorted(set().union(*moas.values()));mo=np.array([[m in moas[k] for m in cols] for k in key])
    # Archived utilities are the negative of the originally measured logarithm of IC50.
    raw=pd.read_csv(G/"gdsc-drug.csv",index_col=0).T
    direct=raw.loc[bank["ids"],bank["acts"]].to_numpy(float)
    assert np.allclose(direct,-bank["y"],equal_nan=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        y=np.stack([np.nanmean(direct[:,idx[k]],1) for k in key],axis=1)
    return dict(chem=key,sf=sf,fp=np.stack([structs[k][1] for k in key]),mo=mo,
        ids=bank["ids"],x=bank["x"],y=y,train=bank["tr"],test=bank["te"],fold=assignment(sf,5))

def seed(k):
    return int.from_bytes(hashlib.sha256(str(k).encode()).digest()[:8],"little")

def cell_sim(x,train):
    scale=np.maximum(x[train].std(0),.1);xx=(x-x[train].mean(0))/scale
    d=np.maximum(0,(xx*xx).mean(1)[:,None]+(xx[train]*xx[train]).mean(1)-2*xx@xx[train].T/len(scale))
    return np.exp(-d)

def background_effect(d,c_train,c_test,drugs):
    # Four similarity exponents and an intercept floor can interpolate common effects and a local RNA predictor.
    y=d["y"][np.ix_(c_train,drugs)];sim=cell_sim(d["x"],c_train)[c_test];out={}
    for gamma in (0.,2.,8.,32.):
        W=np.exp(gamma*(sim-sim.max(1,keepdims=True)))
        out[gamma]=(W@np.nan_to_num(y))/(W@np.isfinite(y)+1e-20)
    return out

def make_probe(d,source,drugs,test,observed):
    cells=np.unique(source["cell"]);ss=np.unique(source["drug"]);fi=[];sc=[];Z=[]
    for k in ss:
        ids=[np.flatnonzero((source["drug"]==k)&(source["cell"]==c))[0] for c in cells]
        fi.append(source["fp"][ids[0]]);sc.append(source["scaffold"][ids[0]]);Z.append(source["delta"][ids].ravel())
    Z=np.stack(Z);sf=np.array(sc);sf_test=set(d["sf"][test]);ix=np.flatnonzero(~np.isin(sf,list(sf_test)))
    if observed:
        pos={c:i for i,c in enumerate(ss)}
        return np.stack([Z[pos[d["chem"][i]]] for i in drugs]),np.stack([Z[pos[d["chem"][i]]] for i in test])
    # Infer a transferable reporter response from the research chemical structure without reading held RNA.
    # The same predictor supplies representations for training and tested GDSC compounds. Use out-of-scaffold predictions on train.
    allfp=np.vstack((fi,d["fp"]));K=tanimoto(allfp);n=len(ss);ps=[]
    for ids in (drugs,test):
        aa=np.empty((len(ids),Z.shape[1]))
        for g in np.unique(d["sf"][ids]):
            q=ids[d["sf"][ids]==g];train=ix[sf[ix]!=g]
            aa[d["sf"][ids]==g]=ridge(K[np.ix_(train,train)],K[np.ix_(n+q,train)],Z[train],1.)
        ps.append(aa)
    return ps

def score(y,p):
    n=len(y);chosen=np.argsort(p,kind="stable")[:3];sel=y[chosen];return [np.min(sel)-np.min(y),sel.mean(),y[chosen[0]]-y.min()]

def run_case(d,source,drugs,measured=False):
    folds=d["fold"];C=tanimoto(d["fp"]);T=tanimoto(d["mo"])
    roles=d["train"];valid=np.array([i for i in roles if seed(d["ids"][i])%5==0]);train=np.setdiff1d(roles,valid)
    summary=defaultdict(list);trace={};pack={}
    methods=["common action","strong direct","reporter RNA","reporter and structure"]
    nfold=len(np.unique(folds[drugs]))
    for f in range(nfold):
        tr=np.array([i for i in drugs if folds[i]!=f]);te=np.array([i for i in drugs if folds[i]==f])
        if len(te)<3 or len(tr)<5:continue
        # Predeclared inner scaffold separate from the outer one, rotated by fold. Use the biological validation subset only.
        selected={};testpred={}
        for step,ct,cv,td,vd in (("develop",train,valid,tr[folds[tr]!=(f+1)%nfold],tr[folds[tr]==(f+1)%nfold]),
                                   ("score",roles,d["test"],tr,te)):
            if len(vd)<3:continue
            bg=background_effect(d,ct,cv,td);kk=C[np.ix_(td,td)];vv=C[np.ix_(vd,td)]
            tk=T[np.ix_(td,td)];tv=T[np.ix_(vd,td)]
            # Hold the outer scaffold out of reporter training even for inner validation.
            probe_source={k:a[~np.isin(source["scaffold"],d["sf"][te])] for k,a in source.items()}
            ap,bp=make_probe(d,probe_source,td,vd,False) if not measured else make_probe(d,source,td,vd,True)
            sk,sv=state_kernel(ap,bp);gold=d["y"][np.ix_(cv,vd)]
            if step=="score":
                pack[str(f)+"/drug"]=vd;pack[str(f)+"/cell"]=cv;pack[str(f)+"/gold"]=gold
            for method in methods:
                criterion={};pred={}
                for gm in ((0.,) if method=="common action" else (0.,2.,8.,32.)):
                    for lam in (.1,1.,8.,64.):
                        if step=="score" and (gm,lam)!=selected[method]:continue
                        if method=="reporter RNA":kg,vg=sk,sv
                        elif method=="reporter and structure":kg,vg=(kk+tk+sk)/3,(vv+tv+sv)/3
                        else:kg,vg=(kk+tk)/2,(vv+tv)/2
                        output=ridge(kg,vg,bg[gm].T,lam).T
                        if step=="score":
                            testpred[method]=output;pack[str(f)+"/"+method]=output
                            if method=="reporter and structure":
                                skipped=ridge(kg,(vv+tv+np.broadcast_to(sv.mean(0),sv.shape))/3,bg[gm].T,lam).T
                                testpred[method+" skip"]=skipped;pack[str(f)+"/"+method+" skip"]=skipped
                                other=ridge(kg,(vv+tv+np.roll(sv,1,axis=0))/3,bg[gm].T,lam).T
                                testpred[method+" swap"]=other;pack[str(f)+"/"+method+" swap"]=other
                        vals=[score(row[ok],pr[ok]) for row,pr in zip(gold,output) if sum(ok:=np.isfinite(row))>=3]
                        if vals:criterion[gm,lam]=tuple(np.mean(vals,axis=0))
                if step=="develop":selected[method]=min(criterion,key=criterion.get)
            if step=="score":
                ref=np.nanmedian(d["y"][np.ix_(roles,vd)],axis=0)
                for i,row in enumerate(gold):
                    ok=np.isfinite(row)&np.isfinite(ref)
                    if sum(ok)<3:continue
                    for m,arr in testpred.items():
                        m1=score(row[ok],arr[i,ok]);sel=score(row[ok]-ref[ok],arr[i,ok])
                        summary[m].append([int(f),str(d["ids"][cv[i]]),*m1,*sel])
                    from screen import random_menu
                    u=random_menu(row[ok]);v=random_menu(row[ok]-ref[ok]);summary["uniform random"].append([int(f),str(d["ids"][cv[i]]),*u[[0,1,3]],*v[[0,1,3]]])
        trace[str(f)]={k:list(v) for k,v in selected.items()}
    result={}
    for k,val in summary.items():
        vals=defaultdict(list)
        for f,c,*scores in val:vals[c].append(scores)
        cs={c:np.mean(s,axis=0).tolist() for c,s in vals.items()}
        result[k]=dict(mean=np.mean(list(cs.values()),axis=0).tolist(),per_background=cs,menus=len(val),cells=len(cs))
    return result,trace,pack

def main():
    d=load_data();source=dict(np.load("screen.npz"));allres={}
    for k,meas in (("all structural candidates",False),("strict reporter overlap, predicted",False),("strict reporter overlap, observed",True)):
        pool=np.arange(len(d["chem"])) if k.startswith("all") else np.flatnonzero(np.isin(d["chem"],source["drug"]))
        case=dict(d)
        if len(pool)<25:
            case["fold"]=np.full(len(d["chem"]),-1);case["fold"][pool]=assignment(d["sf"][pool],3)
        print(k,len(pool),len(set(d["sf"][pool])),np.bincount(case["fold"][pool]),flush=True)
        res,trace,pack=run_case(case,source,pool,meas)
        allres[k]=dict(total_candidates=len(pool),total_scaffolds=len(set(d["sf"][pool])),scores=res,tuning=trace)
        np.savez_compressed("gdsc-"+k.split(",")[-1].strip().replace(" ","-")+".npz",**pack)
    Path("gdsc-results.json").write_text(json.dumps(dict(metrics=["best of 3 regret","selected mean log IC50","top-1 regret",
        "best of 3 relative-sensitivity regret","selected mean relative sensitivity","top-1 relative-sensitivity regret"],
        data=dict(ids=d["ids"].tolist(),chemicals=d["chem"].tolist(),observations=int(np.isfinite(d["y"]).sum()),test=len(d["test"])),
        conditions=allres),indent=2))

if __name__=="__main__":main()
