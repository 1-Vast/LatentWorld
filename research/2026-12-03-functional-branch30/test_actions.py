"""Frozen functional-head adaptation with biological-source holdout."""
import argparse,hashlib,itertools,json
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from torch import nn
from protected import protected_step
from src.world.config import WorldConfig
from src.world.transition import ProgramAnchoredTransition
from panel import load,ridge,encode

def save(f,obj):
    f.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+"\n")

class FunctionalStep(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.operator=ProgramAnchoredTransition(WorldConfig.small(64,groups=2,latent=4,width=8,heads=2,action_dim=n))
        self.readout=nn.Linear(4,1,bias=False)
    def forward(self,z,a):
        z=torch.tensor(np.array(z),dtype=torch.float32)
        a=torch.tensor(np.array(a),dtype=torch.float32)
        result=self.operator(z[:,None],torch.ones((len(z),1),dtype=torch.bool),a[:,None],
                             torch.zeros_like(a[:,None]),source_kind="pretreatment",spatial_mode="off")
        return self.readout(result["delta_self"][:,0])[:,0]

def plans(lines,obs):
    known=set(np.flatnonzero(np.isfinite(obs).all(1)))
    ids=set(range(len(lines)))
    permitted=lambda h:len(known-set(h))>=2
    pairs=[p for p in itertools.combinations(sorted(ids),2) if permitted(p)]
    tr=[p for p in itertools.combinations(sorted(ids),3) if permitted(p)]
    counts=np.zeros(len(lines),int)
    for h in pairs:counts[list(h)]+=1
    selected=pairs.copy()
    while tr and len(selected)<30:
        def order(h):
            a=counts.copy();a[list(h)]+=1
            return (a.var(),hashlib.sha256(str(tuple(lines[k] for k in h)).encode()).hexdigest())
        h=min(tr,key=order);selected.append(h);tr.remove(h);counts[list(h)]+=1
    return selected

def pairs(groups,train):
    entries=[]; weights=[]
    for g in train:
        blocks=[block for block in groups if block[0]==g and len(block[3])>=2]
        for _,_,_,ids,u in blocks:
            comb=list(itertools.combinations(range(len(ids)),2))
            for i,j in comb:
                entries.append((g,ids[i],ids[j],u[i]-u[j]))
                weights.append(1/(len(train)*len(blocks)*len(comb)))
    q=np.asarray(entries)
    return q[:,0].astype(int),q[:,1].astype(int),q[:,2].astype(int),q[:,3],np.array(weights)

def panelmean(groups,nline,n):
    values=defaultdict(list)
    for g,_,_,ids,v in groups:
        for a,u in zip(ids,v):values[g,a].append(u)
    return np.array([[np.median(values[g,a]) for a in range(n)] for g in range(nline)])

def fit(z,obs,x,train,held,groups,means,folder):
    nline,n=means.shape
    acts=np.tile(np.eye(n),(nline,1))
    loc=np.repeat(np.arange(nline),n)
    base=means[train].mean(0)
    ref=z[train].mean(0)
    gg,i,j,delta,w=pairs(groups,train)
    target=delta-(base[i]-base[j])
    scale=max(.05,np.sqrt(np.average(target**2,weights=w)))
    weights=torch.tensor(w,dtype=torch.float32)
    target=torch.tensor(target/scale,dtype=torch.float32)
    def zero(a):
        return torch.zeros(len(a))
    swap=z.copy()
    swap[held]=z[np.roll(held,1)]
    inputs={"open":z,"swapped":swap,"restart":np.nan_to_num(obs,nan=0.)}
    screens={k:[] for k in inputs}
    folder.mkdir(parents=True,exist_ok=True)
    for seed in (17,41):
        torch.manual_seed(seed)
        model=FunctionalStep(n)
        optimizer=torch.optim.Adam(model.parameters(),lr=.004)
        def correction(zz):
            return protected_step(model,zz[loc],acts,ref,zero)
        with torch.no_grad():
            init={key:correction(v).clone() for key,v in inputs.items()}
        for _ in range(6):
            d=correction(z)-init["open"]
            p=d[gg*n+i]-d[gg*n+j]
            loss=(weights*(p-target).square()).sum()
            optimizer.zero_grad();loss.backward();optimizer.step()
        torch.save(model.state_dict(),folder/f"native_{seed}.pt")
        with torch.no_grad():
            for k,zz in inputs.items():
                screens[k].append(scale*(correction(zz)-init[k]).numpy().reshape(nline,n)+base)
    pred={k:np.mean(v,axis=0) for k,v in screens.items()}
    pred["restart"][~np.isfinite(obs).all(1)]=np.nan
    pred["zero"]=np.zeros_like(means)
    pred["common"]=np.broadcast_to(base,means.shape).copy()
    xc=x[train].mean(0)
    wdirect=ridge(x[train]-xc,means[train]-base)
    wlatent=ridge(z[train]-ref,means[train]-base)
    pred["direct"]=base+(x-xc)@wdirect
    pred["linear_state"]=protected_step(lambda zz,a:np.einsum("ij,ij->i",zz@wlatent,a),
                    z[loc],acts,ref,lambda a:a@base).reshape(nline,n)
    np.savez_compressed(folder/"functional_readout.npz",base=base,scale=scale,center=ref,
                        direct_mean=xc,direct_w=wdirect,latent_w=wlatent)
    return pred

def metrics(y,p):
    y=np.asarray(y);p=np.asarray(p)
    best=np.isclose(y,y.max(),rtol=0,atol=1e-10)
    pick=np.isclose(p,p.max(),rtol=0,atol=1e-9)
    i,j=np.triu_indices(len(y),1)
    dy=y[i]-y[j];dp=p[i]-p[j]
    mask=np.abs(dy)>1e-10
    pair=np.where(abs(dp)<=1e-9,.5,(dp*dy)>0)
    return dict(hit=float(best[pick].mean()),regret=float(y.max()-y[pick].mean()),
                pair=float(pair[mask].mean()) if mask.any() else .5,
                rmse=float(np.sqrt(np.mean((dy-dp)**2))))
def main(root,out):
    torch.set_num_threads(1)
    lines,genes,actions,x,par,mid,groups,meta=load(root)
    study=plans(lines,mid)
    assert len(study)==30 and len(set(study))==30
    out.mkdir(parents=True,exist_ok=True)
    tables=panelmean(groups,len(lines),len(actions))
    assert np.isfinite(tables).all()
    save(out/"splits.json",dict(lines=lines,actions=actions,splits=study,meta=meta,
                                measured=[lines[i] for i in np.flatnonzero(np.isfinite(mid).all(1))]))
    archive={}; records=[]
    def evaluate(panel,fold,train,held,own=False):
        z,obs,xuse,encoder=encode(x,par,mid,train,own)
        assert np.isfinite(z[np.r_[train,held]]).all()
        z=np.nan_to_num(z,nan=0.)
        folder=out/"weights"/f"{panel}_{fold}"
        folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/"encoder.npz",**encoder)
        pred=fit(z,obs,xuse,train,held,groups,tables,folder)
        key=f"{panel}_{fold}"
        archive[key+"_z"]=z
        archive[key+"_train"]=train
        archive[key+"_held"]=held
        def score(g,tag,ids,y):
            row=dict(panel=panel,fold=fold,line=lines[g],group=tag,n=len(ids),scores={})
            token=f"{key}_g{g}_{tag}"
            archive[token+"_utility"]=y;archive[token+"_actions"]=ids
            for k,t in pred.items():
                p=t[g,ids]
                if not np.isfinite(p).all():continue
                row["scores"][k]=metrics(y,p);archive[token+"_"+k]=p
            row["changed"]=bool(not np.array_equal(np.flatnonzero(np.isclose(pred["open"][g,ids],pred["open"][g,ids].max(),rtol=0,atol=1e-9)),np.flatnonzero(np.isclose(pred["common"][g,ids],pred["common"][g,ids].max(),rtol=0,atol=1e-9))))
            records.append(row)
        for g in held:
            for idx,grp in enumerate(groups):
                if grp[0]==g and len(grp[3])>=2:score(g,str(idx),grp[3],grp[4])
            score(g,"pooled",np.arange(len(actions)),tables[g])
    for fold,held in enumerate(study):
        tr=np.array(sorted(set(range(len(lines)))-set(held)));he=np.array(held)
        evaluate("primary",fold,tr,he)
    paired=np.flatnonzero(np.isfinite(mid).all(1))
    for fold,he in enumerate(itertools.combinations(paired,2)):
        tr=np.array(sorted(set(paired)-set(he)))
        evaluate("same_study_parent",fold,tr,np.array(he),True)
    np.savez_compressed(out/"predictions.npz",**archive)
    save(out/"scores_full.json",records)
    summary={}
    for panel in ("primary","same_study_parent"):
        for target in ("matched","pooled"):
            subset=[r for r in records if r["panel"]==panel and (r["group"]=="pooled")== (target=="pooled")]
            byline={}
            for line in sorted({r["line"] for r in subset}):
                rs=[r for r in subset if r["line"]==line]
                byline[line]={}
                for k in rs[0]["scores"]:
                    byline[line][k]={m:float(np.mean([r["scores"][k][m] for r in rs])) for m in rs[0]["scores"][k]}
                byline[line]["changed"]=float(np.mean([r["changed"] for r in rs]))
            means={}
            for k in set.union(*(set(row) for row in byline.values()))-{"changed"}:
                available=[row[k] for row in byline.values() if k in row]
                means[k]={m:float(np.mean([row[m] for row in available])) for m in available[0]}
            summary[panel+"_"+target]=dict(means=means,byline=byline,
                 changed=float(np.mean([r["changed"] for r in byline.values()])),
                 unique_groups=len(set((r["line"],r["group"]) for r in subset)))
    save(out/"summary.json",summary)
    print(json.dumps(summary["primary_matched"]["means"]),flush=True)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    args=p.parse_args();main(args.root,args.out)
