"""Independently reconstruct choices, raw functional truth and test-time predictions."""
import hashlib,itertools,json,sys
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from panel import load,encode
from protected import protected_step
from test_actions import FunctionalStep,metrics,save

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main(root):
    out=root/"results"
    lines,genes,acts,x,par,mid,groups,meta=load(root)
    arr=np.load(out/"predictions.npz")
    rows=json.loads((out/"scores_full.json").read_text()); splits=json.loads((out/"splits.json").read_text())
    scores=json.loads((out/"summary.json").read_text())
    for p in (Path(__import__("protected").__file__),):
        assert sha(p)=="100340c57124b287b18bd1e7a47c811497c56d204770e74f646f12ffc56452d5"
    torch.set_num_threads(1)
    deltas=[];cut=[];leak=[];raw=[]; rounds=[]
    extra=defaultdict(lambda:defaultdict(list))
    dispersion=defaultdict(list)
    joint=defaultdict(list)
    for fold,h in enumerate(splits["splits"]):
        h=np.array(h);tr=np.array(sorted(set(range(len(lines)))-set(h)))
        folder=out/"weights"/f"primary_{fold}"
        zz=arr[f"primary_{fold}_z"]
        mp=mid.copy();pp=par.copy()
        mp[h]=np.nan;pp[h]=np.nan
        z,_,_,_=encode(x,pp,mp,tr)
        leak.append(np.abs(z[h]-zz[h]).max())
        pars=np.load(folder/"functional_readout.npz")
        ref=pars["center"]
        aa=np.tile(np.eye(len(acts)),(len(h),1))
        query=np.repeat(z[h],len(acts),axis=0)
        def correction(net):
            return protected_step(net,query,aa,ref,lambda a:torch.zeros(len(a)))
        ppred=[]; torch.set_grad_enabled(False)
        for seed in (17,41):
            torch.manual_seed(seed);model=FunctionalStep(len(acts))
            start=correction(model).clone()
            model.load_state_dict(torch.load(folder/f"native_{seed}.pt",weights_only=True))
            ppred.append((correction(model)-start).numpy())
        replay=np.mean(ppred,axis=0).reshape(len(h),-1)*pars["scale"]+pars["base"]
        for m,g in enumerate(h):
            for j,(key,c1,c2,ids,truth) in enumerate(groups):
                if key!=g or len(ids)<2:continue
                tag=f"primary_{fold}_g{g}_{j}"
                raw.append(float(np.max(np.abs(truth-arr[tag+"_utility"]))))
                cut.append(float(np.max(np.abs(replay[m,ids]-arr[tag+"_open"]))))
                p=arr[tag+"_open"]; base=arr[tag+"_common"]
                hit=lambda v:metrics(truth,v)["hit"]
                low=base.argmax()
                group=lines[g]
                extra[group]["corrected"].append(float(hit(base)==0 and hit(p)>0))
                extra[group]["harmed"].append(float(hit(base)>0 and hit(p)==0))
                extra[group]["common_wrong"].append(float(hit(base)==0))
                dispersion[group].append(float(np.max(np.abs((p-base)-(p-base).mean()))))
                if np.isfinite(mid[g]).all():
                    for lab in ("open","restart","common","swapped"):
                        joint[group,lab].append(hit(arr[tag+"_"+lab]))
        subset=[r for r in rows if r["panel"]=="primary" and r["fold"]==fold and r["group"]!="pooled"]
        def metric(label):
            return float(np.mean([np.mean([r["scores"][label]["hit"] for r in subset if r["line"]==lines[g]]) for g in h]))
        rounds.append(dict(round=fold+1,held=[lines[g] for g in h],
                    groups=len(subset),hit={k:metric(k) for k in ("zero","common","direct","open","swapped")}))
    for row in rows:
        g=lines.index(row["line"]);tag=f"{row['panel']}_{row['fold']}_g{g}_{row['group']}"
        y=arr[tag+"_utility"]
        for key,s in row["scores"].items():
            got=metrics(y,arr[tag+"_"+key])
            deltas.extend(abs(got[k]-s[k]) for k in got)
    assert max(deltas+raw+leak)<1e-10
    assert max(cut)<1e-5
    c=Counter(len(g[3]) for g in groups if len(g[3])>=2)
    n=sum(c.values())
    study=[r for r in rows if r["panel"]=="primary" and r["group"]!="pooled"]
    summary=dict(primary_groups=n,group_sizes=c,unique_within_group_pairs=sum(n*k*(k-1)//2 for k,n in c.items()),
       tested_source_counts=Counter(r["line"] for r in rounds for r in [{"line":g} for g in r["held"]]),
       pure_inference_max_abs=float(max(cut)),raw_utility_max_abs=float(max(raw)),
       erased_held_RNA_max_abs=float(max(leak)),n_checked_scalar_scores=len(deltas),scalar_discrepancy=max(deltas),
       corrected=float(np.mean([np.mean(q["corrected"]) for q in extra.values()])),
       harmed=float(np.mean([np.mean(q["harmed"]) for q in extra.values()])),
       common_wrong=float(np.mean([np.mean(q["common_wrong"]) for q in extra.values()])),
       native_residual_spread=float(np.mean([np.mean(v) for v in dispersion.values()])),
       matched_four={lab:float(np.mean([np.mean(v) for (g,k),v in joint.items() if k==lab])) for lab in ("open","restart","common","swapped")},
       archive={f.name:dict(size=f.stat().st_size,sha256=sha(f)) for f in (out/"predictions.npz",out/"scores_full.json",out/"splits.json",out/"summary.json",root/"FREEZE.md",root/"LUNG-LOCK.md",
       root/"raw/dtp2.xlsx",root/"raw/dtp_rna.gz")})
    save(out/"audit.json",summary);save(out/"rounds.json",rounds)
    print(json.dumps({k:v for k,v in summary.items() if k!="archive"}))
if __name__=="__main__":main(Path(sys.argv[1]))
