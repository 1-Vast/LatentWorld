"""Replay CHLA-9 folds and compute treatment contrasts by explicitly enumerating action pairs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


def read(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def check_fold(d,z,f,kind):
    tr,te=f["train"],f["test"]
    lin,stage=d["lineage"],d["phase"]
    start,mid=d["start"],d["mid"]
    held=np.unique(lin[te]); rounds=np.unique(stage[te]//2)
    assert len(held)==2 and len(rounds)==1
    cycle=rounds.item()
    eligible=(~np.isin(lin,held))&(stage//2!=cycle)&(np.where(stage==0,-1,(stage-1)//2)!=cycle)
    if kind=="past_only":
        eligible &= stage//2 <cycle
    np.testing.assert_array_equal(tr,np.flatnonzero(eligible))
    assert not set(lin[tr])&set(lin[te])
    assert not set(d["samples"][np.r_[mid[tr],start[tr]]])&set(d["samples"][mid[te]])
    rows=np.flatnonzero(np.isin(lin,held)&(stage//2==cycle))
    match=[k for k in np.unique(stage[rows]) if np.sum(stage[rows]==k)==2]
    np.testing.assert_array_equal(te,rows[np.isin(stage[rows],match)])
    for r in np.r_[tr,te]:
        code=("vdc" if stage[r]%2==0 else "ec")+str(stage[r]//2+1)
        assert d["samples"][mid[r]]==f"{code}.{lin[r]}"
        if stage[r]==0:
            assert d["samples"][start[r]]=="wt.0"
        else:
            a=stage[r]-1
            prev=("vdc" if a%2==0 else "ec")+str(a//2+1)
            assert d["samples"][start[r]]==f"{prev}.{lin[r]}"
    p=stage[te]
    def x(v,ph):
        return np.column_stack((v,ph%2,ph/10,v*(ph%2)[:,None]))
    def aff(key,value):
        return ((value-f["w_"+key+"_mean"])/f["w_"+key+"_scale"])@f["w_"+key+"_coef"]+f["w_"+key+"_bias"]
    truth=d["replicates"][te].mean(2)
    np.testing.assert_array_equal(truth,f["truth"])
    origin=z[start[te]]
    state=origin.copy()
    for _ in range(4):
        half=state+aff("field",x(state,p))/8
        state+=aff("field",x(half,p))/4
    np.testing.assert_allclose(state,f["mid_pred_z"],atol=3e-9)
    np.testing.assert_allclose(aff("midreader",state),f["mid_pred_rna"],atol=3e-9)
    other=f["donor"]
    np.testing.assert_array_equal(stage[other],p)
    assert np.all(lin[other]!=lin[te]) and set(other)==set(te)
    lut={row:i for i,row in enumerate(te)}
    perm=np.array([lut[r] for r in other])
    for k,v in (("open",state),("skip",origin),("restart",z[mid[te]]),
                ("swap",origin+(state-origin)[perm]),("swap_whole",state[perm])):
        np.testing.assert_allclose(aff("decoder",x(v,p)),f[k],atol=3e-9)
    for kind in ("latent","rna"):
        tag="w_direct_"+kind+"_"
        np.testing.assert_array_equal(f[tag+"rows"],tr)
        raw=z[start] if kind=="latent" else d["rna"][start][:,d["observed"]].astype(float)
        blocks=(raw,np.column_stack((stage%2,stage/10)),raw*(stage%2)[:,None])
        counts={l:int((lin[tr]==l).sum()) for l in np.unique(lin[tr])}
        q=np.array([1/(len(counts)*counts[l]) for l in lin[tr]])
        kt=np.zeros((len(tr),len(tr)));cross=np.zeros((len(te),len(tr)))
        for n,b in enumerate(blocks):
            mean=q@b[tr]; sd=np.sqrt(q@(b[tr]-mean)**2);sd[sd<1e-7]=1.
            sd*=np.sqrt(b.shape[1]*len(blocks))
            np.testing.assert_allclose(mean,f[tag+f"m{n}"],atol=3e-8)
            np.testing.assert_allclose(sd,f[tag+f"s{n}"],atol=3e-8)
            feat=(b-mean)/sd
            kt+=feat[tr]@feat[tr].T;cross+=feat[te]@feat[tr].T
        yt=d["replicates"][tr].mean(2);base=q@yt;alpha=f[tag+"penalty"].item()
        dual=np.linalg.solve(kt+np.diag(alpha/q),yt-base)
        np.testing.assert_allclose(cross@dual+base,f["direct_"+kind],atol=3e-8)
    grid=f["direct_validation"]
    best=grid[grid[:,2].argmin()]
    choice="latent" if best[0]==0 else "rna"
    assert choice==f["direct_choice"].item()
    np.testing.assert_array_equal(f["direct_"+choice],f["direct_selected"])
    return te


def aggregate(d,folder,summary):
    pairs=defaultdict(lambda:defaultdict(list))
    losses=defaultdict(lambda:defaultdict(list))
    a,b=np.triu_indices(len(d["action_id"]),1)
    keys=("open","skip","swap","swap_whole","restart","prefix_mean","direct_latent","direct_rna","direct_selected")
    folds=sorted(folder.glob("fold_*.npz"))
    assert len(folds)==summary["folds"]
    for path in folds:
        f=read(path)
        te=check_fold(d,d["static_z"],f,folder.name)
        for k in keys:
            e=f[k]-f["truth"];branch=e[:,a]-e[:,b]
            for h,row in enumerate(te):
                losses[k][int(d["lineage"][row]),int(d["phase"][row])].append((e[h]@e[h]/len(e[h]),np.mean(branch[h]**2)))
            for phase in np.unique(d["phase"][te]):
                r,s=np.flatnonzero(d["phase"][te]==phase)
                interaction=np.mean((branch[r]-branch[s])**2)
                for h in (r,s):
                    pairs[k][int(d["lineage"][te[h]]),int(phase)].append(interaction)
    for k in keys if folds else ():
        reg=summary["scores"][k]
        lins=np.unique([g for g,_ in pairs[k]])
        per=[];ref=[]
        for g in lins:
            pe=np.mean([np.mean(v) for (l,ph),v in pairs[k].items() if l==g])
            er=np.mean([np.mean(v,axis=0) for (l,ph),v in losses[k].items() if l==g],axis=0)
            per.append(pe);ref.append(er)
            np.testing.assert_allclose(reg["lineages"][str(g)]["interaction_rmse"],np.sqrt(pe),atol=3e-9)
        np.testing.assert_allclose(reg["lineage_by_action_rmse"],np.sqrt(np.mean(per)),atol=3e-9)
        np.testing.assert_allclose([reg["menu_rmse"],reg["branch_contrast_rmse"]],np.sqrt(np.mean(ref,axis=0)),atol=3e-9)
    return {"folds":len(folds),"explicit_numeric_dose_pairs":len(a),"scored_methods":len(keys) if folds else 0}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    args=cli.parse_args()
    d=read(args.out/"populations.npz");s=json.loads((args.out/"summary.json").read_text())
    assert np.isfinite(d["replicates"]).all() and d["replicates"].shape[2]==3
    assert len(np.unique(d["action_id"]))==len(d["action_id"]) and np.isfinite(d["action_concentration"]).all()
    msg={name:aggregate(d,args.out/name,s[name]) for name in ("leave_lineages_and_cycle","past_only")}
    (args.out/"verification.json").write_text(json.dumps({"verified":True,**msg},indent=2)+"\n")
    print(json.dumps(msg))


if __name__=="__main__":
    main()
