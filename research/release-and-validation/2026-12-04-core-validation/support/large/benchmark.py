"""End-to-end dense versus positive-support inference on 2,048 real cells."""
import hashlib
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import DRUG, PANEL, RAW, load_experiment, seed, tick, tokens
from external import advance, restrict
from quadrature import support_points


def load_pools(genes):
    with h5py.File(RAW) as raw:
        def cat(name):
            field = raw[name]
            return field["categories"].asstr()[:][field["codes"][:]]
        line = cat("obs/cell_line")
        vehicle = ((cat("obs/perturbation") == "control") &
                   (raw["obs/dose_value"][:] == 0) & (raw["obs/time"][:] == 24))
        axis = cat("var/ensembl_id")
        cols = [np.flatnonzero(axis == g).item() for g in genes]
        ids, sizes = {}, {}
        for group in sorted(set(line[vehicle])):
            available = np.flatnonzero(vehicle & (line == group))
            sizes[group] = len(available)
            ids[group] = np.sort(np.random.default_rng(seed(group)).choice(available, 2048, replace=False))
        selected = np.unique(np.concatenate(list(ids.values())))
        assert len(selected) == len(ids)*2048
        ptr = raw["X/indptr"][:]
        x = np.empty((len(selected),len(genes)), np.float32)
        for start in np.unique(selected//2048)*2048:
            stop = min(start+2048, len(ptr)-1)
            l,r = selected.searchsorted([start,stop])
            a,b = ptr[[start,stop]]
            block = csr_matrix((raw["X/data"][a:b],raw["X/indices"][a:b],ptr[start:stop+1]-a),
                               shape=(stop-start,len(axis)))[selected[l:r]-start]
            x[l:r] = np.log1p(1e4*block[:,cols].toarray()/np.maximum(1,np.asarray(block.sum(axis=1))))
        return {k:x[selected.searchsorted(v)] for k,v in ids.items()}, ids, sizes


def query(world, state, actions, batch, mass=None, cells=False):
    output = []
    for start in range(0,len(actions[0]),batch):
        step = advance(world,state,[v[start:start+batch] for v in actions],1,24)
        y = world.decode(step["z"])
        if not cells:
            y = y.mean(1) if mass is None else (y*mass[None,:,None]).sum(1)
        output.append(y)
    return torch.cat(output)


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    config = json.loads((ROOT/"panel.json").read_text())
    panel = np.load(PANEL)
    d = np.load(DRUG/"wells.npz")
    data, source_ids, sizes = load_pools(panel["genes"])
    model,_,scale = load_experiment(DRUG/"a-19-inherit.pt","cuda")
    model.eval()
    world = model.world
    assert not bool(world.transition.spatial_effect_enabled)
    lookup = {name:i for i,name in enumerate(d["condition_id"])}
    fp = d["action_fp_x"]
    probes = [lookup[name] for name in config["probe"]]
    registry = {}
    for i, (drug,dose) in enumerate(zip(d["condition_id"],d["intensity"])):
        if dose>0 and drug not in config["probe"]:
            registry[drug,float(dose)] = i
    pairs = sorted(registry, key=seed)
    assert len(pairs)>=240
    rows = [registry[k] for k in pairs[:240]]
    ood = d["split"][rows]=="test"
    assert ood.any()
    full, samples, timing, profiles = {},{},[],[]
    for group,x in data.items():
        xt = torch.from_numpy(x).cuda()[None]
        obs = torch.ones_like(xt,dtype=torch.bool)
        state_in = dict(x=scale.transform(xt,obs),observed=obs,valid=obs.any(-1))
        def action_bank(n):
            return tokens(model,fp[rows[:n]],d["intensity"][rows[:n]],"cuda")
        def probe_bank():
            dose = config["probe_dose"]
            return tokens(model,fp[probes+[probes[0]]],[dose,dose,0],"cuda")
        def route(n,batch,method):
            state = world.initial_state(state_in)
            action = action_bank(n)
            if method=="dense":
                return query(world,state,action,batch).cpu().numpy()
            probe = query(world,state,probe_bank(),3,cells=True).cpu().numpy()
            pts, w = support_points(np.concatenate(probe-probe.mean(0),axis=1),8)
            weights = xt.new_tensor(w)
            ref = xt.new_tensor(probe[-1])
            y = query(world,restrict(state,pts),action,batch,weights)
            samples[group] = (pts,w)
            return (y+ref.mean(0)-(ref[pts]*weights[:,None]).sum(0)).cpu().numpy()
        if not timing:
            state = world.initial_state(state_in)
            a = action_bank(2)
            old = query(world,state,a,2)
            # The native output is a zero adjacency when spatial input and effect
            # are absent. A zero-stride view has identical shape and values.
            world.transition._weights = lambda coords,valid,coord_valid,mode,dtype: torch.zeros(
                (),device=valid.device,dtype=dtype).expand(len(valid),valid.shape[1],valid.shape[1])
            torch.testing.assert_close(old,query(world,state,a,2),rtol=0,atol=0)
        for n in (12,64,240):
            best = {}
            for method in ("dense","sparse"):
                candidates = sorted({min(b,n) for b in (8,32,64,128,240)})
                for b in candidates:
                    route(n,b,method)
                    ts=[]
                    for _ in range(2):
                        t=tick(); route(n,b,method);ts.append(tick()-t)
                    profiles.append(dict(group=group,n=n,method=method,batch=b,seconds=ts))
                best[method] = min((v for v in profiles if (v["group"],v["n"],v["method"])==(group,n,method)),
                                   key=lambda v:np.median(v["seconds"]))["batch"]
            for rep in range(7):
                record = dict(group=group,n=n,rep=rep,batches=best)
                for method in (("dense","sparse") if rep%2==0 else ("sparse","dense")):
                    t=tick(); y=route(n,best[method],method);record[method]=tick()-t
                    full[f"{group}-{n}-{method}"]=y*scale.std+scale.mean
                timing.append(record)
            print(group,n,best,[np.median([v[m] for v in timing if (v["group"],v["n"])==(group,n)]) for m in ("dense","sparse")],flush=True)
    raw={}
    vals={}
    for group in data:
        pts,w = samples[group]
        raw[group+"-source"]=source_ids[group]
        raw[group+"-indices"]=pts
        raw[group+"-weight"]=w
        row = full[group+"-240-sparse"]-full[group+"-240-dense"]
        ix = np.flatnonzero(ood)
        i,j=np.triu_indices(len(ix),1)
        left,right=ix[i],ix[j]
        valid=np.array([pairs[a][0]!=pairs[b][0] and pairs[a][1]==pairs[b][1] for a,b in zip(left,right)])
        assert valid.any()
        vals[group] = dict(arm_rmse=float(np.sqrt((row[ix]**2).mean(1)).mean()),
                    matched_dose_branch_rmse=float(np.sqrt(((row[left[valid]]-row[right[valid]])**2).mean(1)).mean()),
                    observed_matched_pairs=int(sum(valid)),count_heldout=int(len(ix)),n_selected=len(pts))
    np.savez_compressed("predictions.npz",**full,**raw)
    summary=dict(gpu=torch.cuda.get_device_name(),model="a-19-inherit",source_counts=sizes,
                 n=2048,timing=timing,calibration=profiles,metrics=vals,
                 source_sha={k:hashlib.sha256(v.tobytes()).hexdigest() for k,v in source_ids.items()},
                 menu=pairs[:240],heldout=ood.tolist())
    Path("results.json").write_text(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
