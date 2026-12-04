"""Extra strong controls, a true 24+48h continuation and amortized timings."""
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiment import DRUG, PANEL, load_experiment, tokens, forward, origins, seed, tick
from quadrature import support_points
from score import rmse


def partition(arr, budget=8):
    n=len(arr["source_cells"])
    probe=arr["probe"];ref=probe[-1]
    def join(probe):
        return np.concatenate(probe,axis=1)
    modes={"absolute_plus_ref":join(probe),"centered_three":join(probe-probe.mean(0)),
           "active_pair":probe[0]-probe[1]}
    out={k:support_points(x,budget) for k,x in modes.items()}
    for k in ("contrasts","reference","latent","absolute","rna","random"):
        out[k]=(arr[f"{k}_{budget}_ids"],arr[f"{k}_{budget}_mass"])
    return out


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    meta=json.loads(Path("groups.json").read_text()); cfg=json.loads(Path("panel.json").read_text())
    d=np.load(DRUG/"wells.npz"); panel=np.load(PANEL)
    idx=np.load(DRUG/"raw-indices.npz")["old_rows"]
    groups=sorted(set(meta.values()))
    source,_=origins(groups,panel["genes"])
    record=[]; speed=[]; replay=0.; all_pred={}
    train=np.flatnonzero((d["split"]=="train")&(d["elapsed_hours"]==24))
    pids=[train[np.flatnonzero(d["condition_id"][train]==g)[0]] for g in cfg["probe"]]
    f=d["action_fp_x"]
    for run_seed in (19,43):
        model,_,stats=load_experiment(DRUG/f"a-{run_seed}-inherit.pt","cuda"); model.eval()
        p_levels=[cfg["probe_dose"]]*2+[0.]
        pilot=tokens(model,np.concatenate([f[pids],f[pids[:1]]]),p_levels,"cuda")
        for tag,g in meta.items():
            if int(tag.split("-")[0])!=run_seed:continue
            a=np.load(tag+".npz"); rows=a["rows"]
            xt=torch.from_numpy(source[g]).cuda()[None];obs=torch.ones_like(xt,dtype=torch.bool)
            data=dict(x=stats.transform(xt,obs),observed=obs,valid=obs.any(-1))
            t=tick(); state=model.world.initial_state(data); enc=tick()-t
            q=tokens(model,f[rows],d["intensity"][rows],"cuda")
            support=partition(a)
            for h in [(24,),(24,48)]:
                full=forward(model,state,q,hours=h)
                ref=forward(model,state,[v[-1:] for v in pilot],hours=h)[0]
                full_mean=full.mean(1)*stats.std+stats.mean
                y=np.full_like(full_mean,np.nan)
                if len(h)==1:
                    y=panel["target"][idx[rows]]
                    np.testing.assert_allclose(full_mean,a["dense"],atol=3e-6)
                elif g=="sciplex/vehicle/A549/rep2/plate34/24.0":
                    labels=panel["labels"]; old=labels[idx[rows]]
                    for i,row in enumerate(old):
                        # Same donor-independent cell line, replicate, dose and drug on corresponding late plate.
                        j=np.flatnonzero((labels[:,0]=="A549")&(labels[:,1]=="rep2")&(labels[:,2]=="plate52")&
                               (labels[:,3]=="72.0")&(labels[:,4]==row[4])&(labels[:,5]==row[5]))
                        if len(j)==1: y[i]=panel["target"][j[0]]
                all_pred[tag+"-truth-"+str(len(h))]=y
                all_pred[tag+"-dense-"+str(len(h))]=full_mean
                for mode,(pts,mass) in support.items():
                    small=forward(model,state,q,pts,hours=h)
                    pred=(ref.mean(0)+np.einsum("n,anp->ap",mass,small-ref[pts]))*stats.std+stats.mean
                    np.testing.assert_allclose(small,full[:,pts],atol=4e-5,rtol=5e-5)
                    if len(h)==1 and mode=="contrasts":
                        replay=max(replay,float(np.max(np.abs(pred-a["contrasts_8"]))))
                    all_pred[tag+"-"+mode+"-"+str(len(h))]=pred
                    valid=[(i,j) for i,j in combinations(range(len(rows)),2) if a["condition"][i]!=a["condition"][j] and a["dose"][i]==a["dose"][j]]
                    left,right=np.array(valid).T
                    p=pred[left]-pred[right]
                    err=rmse(p,full_mean[left]-full_mean[right])
                    observed=np.isfinite(y[left,0])&np.isfinite(y[right,0])
                    record.append(dict(mode=mode,stage=len(h),group=g,seed=run_seed,pairs=len(p),
                        fidelity=float(err.mean()),arm_fidelity=float(rmse(pred,full_mean).mean()),actual_count=int(observed.sum()),
                        observed_arm_count=int(np.isfinite(y[:,0]).sum()),
                        measured=float(rmse(p[observed],(y[left]-y[right])[observed]).mean()) if observed.any() else None))
            # All source genes are already read. Repeat a fixed panel for a controlled throughput
            # benchmark; these repetitions do not count as additional independent drug observations.
            if run_seed==19 and g==groups[0]:
                tokens_large=[x.repeat((int(np.ceil(256/len(rows))),1,1))[:256] for x in q]
                for m in (len(rows),64,256):
                    token=[x[:m] for x in tokens_large]
                    for repeat in range(5):
                        times={}
                        for route in (("dense","sketch") if repeat%2==0 else ("sketch","dense")):
                            t=tick(); z=model.world.initial_state(data)
                            if route=="dense":
                                answer=forward(model,z,token).mean(1)
                            else:
                                ps=forward(model,z,pilot); base=ps[-1];feat=np.concatenate(ps[:2]-base[None],axis=1)
                                pts,mass=support_points(feat,8)
                                small=forward(model,z,token,pts)
                                answer=base.mean(0)+np.einsum("n,anp->ap",mass,small-base[pts])
                            times[route]=tick()-t
                            assert np.isfinite(answer).all()
                        speed.append(dict(n=m,repeat=repeat,**times))
    assert replay<1e-5
    np.savez_compressed("continued-predictions.npz",**all_pred)
    summary={}
    for h in (1,2):
        summary[h]={}
        for mode in sorted(set(r["mode"] for r in record)):
            v=[r for r in record if r["mode"]==mode and r["stage"]==h]
            seen=[r["measured"] for r in v if r["measured"] is not None]
            summary[h][mode]=dict(fidelity=float(np.mean([r["fidelity"] for r in v])),
                 arm_fidelity=float(np.mean([r["arm_fidelity"] for r in v])),measured=float(np.mean(seen)) if seen else None)
    times={str(n):{k:float(np.median([r[k] for r in speed if r["n"]==n])) for k in ("dense","sketch")} for n in sorted(set(r["n"] for r in speed))}
    counts=[r for r in record if r["mode"]=="contrasts" and r["stage"]==2 and r["seed"]==19]
    out=dict(scores=summary, seconds=times,replay=replay, raw_counts=counts, all_records=record)
    Path("continued.json").write_text(json.dumps(out,indent=2))
    print(json.dumps(summary),times)


if __name__=="__main__":
    main()
