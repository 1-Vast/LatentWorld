"""Unseen drug/vehicle predictions with a response-matched weighted cell population."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import h5py
import numpy as np
from scipy.sparse import csr_matrix
import torch

from quadrature import support_points, readout

BASE=Path("/root/autodl-tmp")
CORE=BASE/"lcw_five_phase_20261204.6ErK9G/core"
sys.path.insert(0,str(CORE))
from src.world.training import load_experiment

RESEARCH=BASE/"lcw_time_core_ba8d2e46/project/research"
DRUG=RESEARCH/"2026-12-02-core-integration/drug"
PANEL=RESEARCH/"2026-12-02-staged-world/drug/panel.npz"
RAW=BASE/"datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad"


def seed(value):
    return int.from_bytes(hashlib.sha256(str(value).encode()).digest()[:8],"big")


def origins(groups, genes):
    with h5py.File(RAW) as f:
        def cat(key):
            col=f[key]
            return col["categories"].asstr()[:][col["codes"][:]]
        assay=cat("obs/perturbation")
        lines, reps, plates=(cat("obs/"+k) for k in ("cell_line","replicate","plate"))
        keep=(assay=="control") & (f["obs/dose_value"][:]==0) & (f["obs/time"][:]==24)
        axis=cat("var/ensembl_id")
        columns=[np.flatnonzero(axis==g).item() for g in genes]
        ptr=f["X/indptr"][:]
        ids={}
        for group in groups:
            line,rep,plate,h=group.split("/")[-4:]
            source=np.flatnonzero(keep&(lines==line)&(reps==rep)&(plates==plate))
            assert float(h)==24 and len(source)>0
            ids[group]=np.sort(np.random.default_rng(seed(group)).choice(source,min(256,len(source)),replace=False))
        selected=np.unique(np.concatenate(list(ids.values())))
        values=np.zeros((len(selected),len(genes)),dtype=np.float32)
        for start in np.unique(selected//2048)*2048:
            end=min(start+2048,len(ptr)-1)
            l,r=selected.searchsorted([start,end]); a,b=ptr[[start,end]]
            mat=csr_matrix((f["X/data"][a:b],f["X/indices"][a:b],ptr[start:end+1]-a),shape=(end-start,len(axis)))[selected[l:r]-start]
            values[l:r]=np.log1p(mat[:,columns].toarray()*1e4/np.maximum(1,np.asarray(mat.sum(1))))
        return {g:values[selected.searchsorted(ids[g])] for g in groups},ids


def tokens(model, features, levels, device):
    x=torch.as_tensor(features,dtype=torch.float32,device=device)
    dose=torch.as_tensor(levels,dtype=torch.float32,device=device)
    active=dose>0
    condition=dict(features={"fp":x},masks={"fp":active[:,None].expand_as(x)},intensity=dose,active=active)
    return model.action(condition),model.reference(condition)


def forward(model,state,toks,indices=None,hours=(24,)):
    """Same cellwise native propagation for dense and sparse supports, in batches of eight arms."""
    if indices is not None:
        state=dict(state,z=state["z"][:,indices],valid=state["valid"][:,indices])
    pieces=[]
    for first in range(0,len(toks[0]),8):
        active,ref=[t[first:first+8] for t in toks]
        n=len(active)
        s={k:v.expand(n,*v.shape[1:]) for k,v in state.items()}
        for i,dt in enumerate(hours):
            s=model.world.step(s,active,ref,source_kind="pretreatment" if i else "contemporaneous_control",
                event=torch.full((n,),2 if i else 1,device=active.device,dtype=torch.long),
                elapsed_hours=active.new_full((n,),float(dt)))
        pieces.append(model.world.decode(s["z"]).detach().cpu().numpy())
    return np.concatenate(pieces)


def tick():
    torch.cuda.synchronize()
    return time.perf_counter()


@torch.inference_mode()
def main():
    torch.set_num_threads(1); device="cuda"
    d=np.load(DRUG/"wells.npz"); panel=np.load(PANEL)
    ref_idx=np.load(DRUG/"raw-indices.npz")["old_rows"]
    np.testing.assert_array_equal(panel["genes"],d["feature_names"])
    test=np.flatnonzero((d["split"]=="test")&(d["elapsed_hours"]==24))
    train=np.flatnonzero((d["split"]=="train")&(d["elapsed_hours"]==24))
    origins_ids=np.unique(d["source_id"][test])
    sources,ids=origins(origins_ids,panel["genes"])
    probe_names=sorted(set(d["condition_id"][train]),key=seed)[:2]
    assert set(probe_names).isdisjoint(d["condition_id"][test])
    pids=[train[np.flatnonzero(d["condition_id"][train]==g)[0]] for g in probe_names]
    f,pdose=d["action_fp_x"],np.median(d["intensity"][train])
    aggregate=[]; stores={}
    for run_seed in (19,43):
        model,_,stats=load_experiment(DRUG/f"a-{run_seed}-inherit.pt",device);model.eval()
        assert not bool(model.world.transition.spatial_effect_enabled)
        pilot=tokens(model,np.concatenate([f[pids],f[pids[:1]]]),[pdose,pdose,0.],device)
        for number,g in enumerate(origins_ids):
            rows=test[d["source_id"][test]==g]; x=sources[g]
            xt=torch.from_numpy(x).to(device)[None]
            obs=torch.ones_like(xt,dtype=torch.bool)
            state=model.world.initial_state(dict(x=stats.transform(xt,obs),observed=obs,valid=obs.any(-1)))
            q=tokens(model,f[rows],d["intensity"][rows],device)
            if number==0:
                forward(model,state,pilot)
            tic=tick(); probe=forward(model,state,pilot); pilot_sec=tick()-tic
            ref=probe[-1]; tic=tick(); full=forward(model,state,q); full_sec=tick()-tic
            truth=panel["target"][ref_idx[rows]]
            # Model decoder uses training-standardized RNA; convert to the raw panel unit.
            scale=np.asarray(stats.std); center=np.asarray(stats.mean)
            estimates=full.mean(1)*scale+center
            tag=f"{run_seed}-{number}"
            arrays=dict(dense=estimates,truth=truth,condition=d["condition_id"][rows],dose=d["intensity"][rows],source_cells=ids[g],rows=rows,
                        probe=probe,latent=state["z"][0].cpu().numpy())
            rng=np.random.default_rng(seed(g))
            rel=probe[:2]-ref[None]
            features=dict(rna=x,latent=arrays["latent"],reference=ref,absolute=np.concatenate(probe[:2],axis=1),
                          contrasts=np.concatenate(rel,axis=1),shuffled=np.concatenate(rel,axis=1)[rng.permutation(len(x))])
            for budget in (4,8,16):
                random_idx=rng.choice(len(x),min(budget,len(x)),replace=False)
                for kind in (*features,"random"):
                    tic=tick()
                    if kind=="random":
                        choice=random_idx; mass=np.ones(len(choice))/len(choice)
                    else:
                        choice,mass=support_points(features[kind],budget)
                    compress_sec=tick()-tic
                    tic=tick(); small=forward(model,state,q,choice); small_sec=tick()-tic
                    result=np.stack([readout(ref.mean(0),ref[choice],action,mass) for action in small])*scale+center
                    np.testing.assert_allclose(small,full[:,choice],atol=4e-5,rtol=5e-5)
                    k=f"{kind}_{budget}"
                    arrays[k]=result; arrays[k+"_ids"]=choice; arrays[k+"_mass"]=mass
                    if kind=="random":
                        arrays[f"naive_{budget}"]=small.mean(axis=1)*scale+center
                    aggregate.append(dict(seed=run_seed,group=g,kind=kind,budget=budget,cells=len(x),arms=len(rows),
                         pilot=pilot_sec,full=full_sec,compress=compress_sec,query=small_sec))
            np.savez_compressed(tag+".npz",**arrays)
            stores[tag]=g
    Path("timing.json").write_text(json.dumps(aggregate))
    Path("groups.json").write_text(json.dumps(stores))
    Path("panel.json").write_text(json.dumps(dict(probe=[str(x) for x in probe_names],probe_dose=float(pdose),wells=len(test),
       groups=len(origins_ids),genes=len(panel["genes"]),model="a-19/43-inherit",source=str(RAW)),indent=2))


if __name__=="__main__":
    main()
