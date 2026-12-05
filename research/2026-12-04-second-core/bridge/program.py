"""Lock one RNA program on cross-fitted discovery forecasts, then test that same program."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from exercise_filter import direct, external, loss, splits


def extract(path,unit_name,split_name=None):
    data=np.load(path)
    folds=sorted({int(k.split("/")[0]) for k in data.files})
    out={}
    for i in folds:
        root=f"{i}/"
        donor=data[root+unit_name]; batch=donor if split_name is None else data[root+split_name]
        sel=list(("baseline","filter","plain","first only","future only","extra direct"))
        for k in sel+["truth"]:
            out.setdefault(k,[]).extend(data[root+k])
        update=data[root+"filter"]-data[root+"baseline"]
        truth=data[root+"truth"];base=data[root+"baseline"]
        for j,u in enumerate(donor):
            peers=(donor!=u)
            if split_name is not None:
                peers &= (batch==batch[j])
            assert peers.any()
            # Store pointwise squared errors. All legal wrong persons contribute
            # equally to each target; compute RMSE for each pair before averaging.
            out.setdefault("swaps",[]).append((base[j:j+1]+update[peers]-truth[j])**2)
        out.setdefault("donor",[]).extend(donor);out.setdefault("batch",[]).extend(batch)
    return {k:(v if k=="swaps" else np.asarray(v)) for k,v in out.items()}


def errors(d,idx):
    a={k:loss(d[k][:,idx],d["truth"][:,idx]) for k in ("filter","baseline","plain","first only","future only","extra direct")}
    a["single swaps"]=np.array([np.sqrt(v[:,idx].mean(1)).mean() for v in d["swaps"]])
    return a


def discover():
    y,genes,groups,time,role=external("tcell")
    source=Path("/root/autodl-tmp/latentcellworld_phase4_r2_20261130/resources/reactome98/Ensembl2Reactome.txt")
    external_axis=set(Path("sanger/panel.txt").read_text().split())
    diff=np.abs(y.mean(0)[1:]-y.mean(0)[0]).max(0)
    eligible={g:i for i,g in enumerate(genes) if diff[i]>=.4 and g in external_axis}
    pathways={};descriptions={}
    with source.open() as f:
        for line in f:
            gene,rid,url,desc,evidence,species=line.rstrip().split("\t")
            if species=="Homo sapiens" and gene in eligible:
                pathways.setdefault(rid,set()).add(gene);descriptions[rid]=desc
    d=extract("tcell-forecasts.npz","units")
    cv=[]
    for rid,gs in pathways.items():
        if len(gs)<15: continue
        e=errors(d,sorted(eligible[g] for g in gs));gain=[]
        for i in range(len(groups)):
            retained=np.arange(len(groups))!=i
            gain.append(min((e[op]-e["filter"])[retained].mean() for op in ("baseline","single swaps","plain")))
        cv.append((float(np.quantile(gain,.1)),rid))
    cv.sort(reverse=True)
    score,rid=cv[0]
    gs=sorted(pathways[rid]) if score>0 else []
    frozen=dict(pathway=rid if gs else None,label=descriptions[rid] if gs else None,score=score,genes=gs,
                candidate_count=len(cv),eligible=sorted(eligible),discovery_units=len(groups),
                discovery={k:float(v.mean()) for k,v in errors(d,[eligible[g] for g in gs]).items()} if gs else {})
    Path("program-frozen.json").write_text(json.dumps(frozen,indent=2))
    print({k:v for k,v in frozen.items() if k not in ("eligible","genes")},len(gs),flush=True)


def confirm():
    lock=json.loads(Path("program-frozen.json").read_text())
    if not lock["genes"]:
        return
    base=Path("sanger"); ds=np.load(base/"CD4_Memory.npz")
    g=ds["genes"].tolist();idx=[g.index(x) for x in lock["genes"]]
    y,units,batches=ds["x"],ds["donor"],ds["batch"]
    d=extract(base/"CD4_Memory-pred.npz","donor","batch")
    e=errors(d,idx)
    # An additional direct comparison chooses its ridge regularization using
    # ONLY this response panel but retains the complete input transcriptome.
    bydonor={}
    for u,v in splits(batches):
        grid={}
        for k in ((m,l,p) for m in ("diag","linear","rbf") for l in (.1,1.,10.) for p in (0.,.5,1.)):
            ss=[]
            for ia,ib in splits(batches[u]):
                a,b=u[ia],u[ib]
                q=direct(y[a,0],y[a,2],y[b,0],k)
                es=loss(q[:,idx],y[b,2][:,idx])
                ss.extend(es[batches[b]==bb].mean() for bb in set(batches[b]))
            grid[k]=np.mean(ss)
        q=direct(y[u,0],y[u,2],y[v,0],min(grid,key=grid.get))
        bydonor.update(zip(units[v],loss(q[:,idx],y[v,2][:,idx])))
    e["program-tuned direct"]=np.array([bydonor[u] for u in d["donor"]])
    b=d["batch"]; unique=np.unique(b)
    ag={k:np.array([v[b==x].mean() for x in unique]) for k,v in e.items()}
    rg=np.random.default_rng(673);boot=rg.integers(len(unique),size=(10000,len(unique)))
    null=[]
    eligible=[g.index(x) for x in lock["eligible"] if x in g]
    for draw in range(300):
        j=rg.choice(eligible,len(idx),replace=False)
        error=loss(d["baseline"][:,j],d["truth"][:,j])-loss(d["filter"][:,j],d["truth"][:,j])
        null.append(np.mean([error[b==x].mean() for x in unique]))
    actual=(ag["baseline"]-ag["filter"]).mean()
    out=dict(study="Soskic memory",pathway=lock["pathway"],n_genes=len(idx),
             RMSE={k:float(v.mean()) for k,v in ag.items()},
             paired_filter_minus={k:np.quantile((ag["filter"]-v)[boot].mean(1),[.025,.975]).tolist() for k,v in ag.items()},
             random_dynamic_sets_at_least_as_good=int(np.sum(np.array(null)>=actual)),random_draws=len(null))
    Path("program-confirm.json").write_text(json.dumps(out,indent=2))
    print(out,flush=True)


if __name__=="__main__":
    discover() if sys.argv[1]=="discover" else confirm()
