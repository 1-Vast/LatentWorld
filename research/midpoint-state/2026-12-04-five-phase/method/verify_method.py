"""Independent masked enumeration, historical weight parity and real CLI replay."""
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from branch_world import branch_losses, build_world
from train_panel import Panel, forward_panel
from src.world.config import WorldConfig
from src.world.model import decoded_rna_mean


def enumerated(pred, truth, strata):
    errors = pred.astype(np.float64) - truth
    terms = {"state": [errors.ravel()], "branch": [], "interaction": []}
    for code in np.unique(strata):
        e = errors[strata == code]
        for a,b in itertools.combinations(range(e.shape[1]),2):
            d = e[:,a] - e[:,b]
            terms["branch"].append(d.ravel())
            for i,j in itertools.combinations(range(len(e)),2):
                terms["interaction"].append(d[i] - d[j])
    out = {}
    for name, values in terms.items():
        v = np.concatenate(values) if values else np.empty(0)
        v = v[np.isfinite(v)]
        out[name] = (len(v),v @ v)
    return out


def masked_contracts():
    rng = np.random.default_rng(24)
    x = torch.tensor(rng.normal(size=(9,4,7)),requires_grad=True)
    raw = rng.normal(size=x.shape)
    raw[rng.random(size=x.shape) < .4] = np.nan
    raw[0] = np.nan
    truth = torch.tensor(raw)
    protocol = torch.tensor([1,1,0,3,1,0,3,1,0])
    losses, counts = branch_losses(x,truth,protocol)
    explicit = enumerated(x.detach().numpy(),raw,protocol.numpy())
    for name,(n,total) in explicit.items():
        assert n == int(counts[name])
        np.testing.assert_allclose(float(losses[name].detach()), total / n, rtol=1e-12)
    sum(losses.values()).backward()
    assert torch.isfinite(x.grad).all() and x.grad[truth.isnan()].abs().sum() == 0
    perm = [8,3,0,7,4,1,6,2,5]
    arm = [3,0,2,1]
    again, ns = branch_losses(x[perm][:,arm],truth[perm][:,arm],protocol[perm])
    for k in losses:
        torch.testing.assert_close(again[k],losses[k])
        assert counts[k] == ns[k]
    empty, ns = branch_losses(x,torch.full_like(x,float("nan")))
    g=torch.autograd.grad(sum(empty.values()),x)[0]
    assert sum(ns.values()) == 0 and g.abs().sum() == 0
    return {k:int(v) for k,v in counts.items()}


def legacy_parity():
    legacy = Path(os.environ["LARRY_CELLS"]).resolve().parent
    sys.path.insert(0,str(legacy))
    from experiment import CONFIG,advance,prep
    old_cwd=Path.cwd()
    differences = []
    try:
        os.chdir(legacy)
        for f in range(5):
            d,xs,mean,scale = prep(f)
            idx = np.flatnonzero(d["fold"] == f)
            for seed,mode,w in itertools.product([71,103],["native","lowrank","mlp"],["state","both"]):
                root = legacy/"artifacts" if mode=="native" else legacy/"factorial/artifacts"
                tag = f"{f}-{seed}-{w}" if mode=="native" else f"{f}-{seed}-{'rank3' if mode=='lowrank' else 'mlp4'}-{w}"
                weights = torch.load(root/(tag+".pt"),map_location="cuda",weights_only=True)
                world = build_world(CONFIG,mode).cuda().eval()
                world.load_state_dict(weights,strict=True)
                with torch.no_grad():
                    result = advance(world,xs[0],idx,mean,scale,False)
                with np.load(root/(tag+".npz")) as original:
                    differences.append(max(np.max(np.abs(result[3].cpu().numpy()-original["mid"])),
                                           np.max(np.abs(result[4].cpu().numpy()-original["end"]))))
    finally:
        os.chdir(old_cwd)
    assert max(differences) < 1e-5
    return {"checkpoints":len(differences),"max_abs_prediction_difference":float(max(differences))}


@torch.no_grad()
def rank_contract():
    config = WorldConfig(**json.loads(Path("config.json").read_text()))
    torch.manual_seed(371)
    world = build_world(config,"lowrank",rank=1).cuda().eval()
    # Exercise a nonzero intervention contribution, not the default zero-init head.
    extra = world.transition.extra
    extra.output.weight.fill_(1.)
    m = torch.randn(4,2,config.groups,device="cuda")
    ac = torch.randn(4,config.action_dim+config.width,device="cuda")
    ref = ac.clone()
    ref[:,:config.action_dim] = 0.
    sensitivity = float((extra(m,ac) - extra(m,ref)).abs().max())
    assert sensitivity > 0
    match = world.transition._program_contrast(world.transition.self_action,m,ac,ac.clone())
    assert torch.count_nonzero(match) == 0
    try:
        build_world(config,"mlp",rank=1)
    except ValueError as error:
        assert "MLP requires rank divisible by 3" in str(error)
    else:
        raise AssertionError("matched MLP accepted a nonintegral comparison width")
    return {"lowrank_rank":1,"nonreference_residual_max":sensitivity,
            "equal_reference_max_abs":float(match.abs().max()),"mlp_rank1_rejected":True}


def protocol_checks():
    # Build a diagnostic schedule with two common-prefix arms and a third distinct arm.
    # This tests routing using archived RNA as a numeric fixture, not biological scoring.
    f=Path("artifacts/fold0.npz")
    with np.load(f) as original:
        p={k:original[k] for k in original.files}
    idx = [0,0,1]
    for name in ("actions","references","hours","events"):
        p[name]=p[name][:,:,idx].copy()
    p["actions"][0,1,1] = [0.,1.]
    p["target"]=p["target"][:,:,idx,:].copy()
    p["target"][:,0,1] = np.nan
    case = Path("artifacts/shared-prefix.npz")
    np.savez_compressed(case,**p)
    mp=Panel(case,"test","cuda",labels=True)
    q=torch.load("artifacts/0-lowrank-0.5.pt",weights_only=True,map_location="cuda")
    world=build_world(WorldConfig(**q["config"]),q["operator"],q["rank"]).cuda().eval()
    world.load_state_dict(q["weights"])
    with torch.no_grad():
        pred, _, ns=forward_panel(world,mp,q["mean"],q["scale"],"siblings")
        other, _, paths=forward_panel(world,mp,q["mean"],q["scale"],"paths")
        assert torch.equal(pred,other) and torch.equal(pred[:,0,0],pred[:,0,1])
        assert ns["state"] == paths["state"] and ns["branch"] < paths["branch"]
        # Check equivalence to two explicit calls of the untouched production rollout().
        x=((mp.x.nan_to_num()-q["mean"])/q["scale"]).masked_fill(~mp.observed,0)
        state=world.initial_state({"x":x,"observed":mp.observed,"valid":mp.valid})
        order=list(range(x.shape[1]-1,-1,-1))
        permuted=world.initial_state({"x":x[:,order],"observed":mp.observed[:,order],"valid":mp.valid[:,order]})
        actions=[torch.as_tensor(p["actions"][0,h,1],device="cuda").expand(len(x),1,-1) for h in range(2)]
        hours=[x.new_full((len(x),),48.) for _ in range(2)]
        events=[torch.full((len(x),),i,device="cuda",dtype=torch.long) for i in (1,2)]
        refs=[torch.zeros_like(a) for a in actions]
        for s in (state,permuted):
            history=world.rollout(s,actions,refs,elapsed_hours=hours,events=events)
            for h,st in enumerate(history):
                torch.testing.assert_close(decoded_rna_mean(world,st)*q["scale"]+q["mean"],pred[:,h,1],atol=1e-5,rtol=1e-5)
        null=world._transition_field(state,actions[0],actions[0],"pretreatment",hours[0],events[0])
        assert null["delta_self"].abs().max()==0
        # Changing the only comparable second arm's reference or clock removes its
        # contrast; its measured endpoint continues to contribute to state loss.
        for field,value in (("hours",24.),("references",np.array([.25,.75]))):
            varied={**p,field:p[field].copy()}
            varied[field][0,1,1]=value
            np.savez_compressed("artifacts/altered-schedule.npz",**varied)
            vp=Panel("artifacts/altered-schedule.npz","test","cuda",labels=True)
            _,_,vc=forward_panel(world,vp,q["mean"],q["scale"],"siblings")
            assert vc["branch"]<ns["branch"] and vc["state"]==ns["state"]
    return {"shared_prefix_identical":True,"reference_max_abs":0.0,"cell_permutation_and_rollout":True,
            "unmatched_durations_and_references_excluded":True,
            "sibling_branch_count":int(ns["branch"]),"all_paths_branch_count":int(paths["branch"])}


def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    out={"masked_counts":masked_contracts(),"historical":legacy_parity(),"state_contract":protocol_checks(),
         "rank_contract":rank_contract()}
    rows, discrepancies, detail = {}, [], {}
    for fold in range(5):
        with np.load(f"artifacts/fold{fold}.npz") as d:
            train=d["split"]=="train"
            y = d["target"][~train]
            s = d["protocol"][~train]
            detail[fold]={"train":int(train.sum()),"test":len(y),
                          "observed_arm_targets":np.isfinite(y).any(-1).sum((0,2)).tolist(),
                          "unpaired_arm_rows":(np.isfinite(y).any(-1).sum(2)==1).sum(0).tolist()}
        for mode,w in itertools.product(["native","lowrank","mlp"],["0","0.5"]):
            tag=f"artifacts/{fold}-{mode}-{w}"
            result=json.loads(Path(tag+"-eval.json").read_text())["metrics"]
            with np.load(tag+".npz") as pred:
                zz=pred["prediction"]
            per=[enumerated(zz[:,h],y[:,h],s) for h in range(2)]
            for k in result:
                n=sum(v[k][0] for v in per)
                total=sum(v[k][1] for v in per)
                assert n==result[k]["count"]
                discrepancies.append(abs(result[k]["rmse"]-np.sqrt(total/n)))
            d6rows=np.isfinite(y[:,1]).all((1,2))
            delta=(zz[:,1,0]-zz[:,1,1])-(y[:,1,0]-y[:,1,1])
            d6=np.sqrt(np.mean(delta[d6rows].astype(np.float64)**2,axis=1)).tolist()
            rows.setdefault(f"{mode}/{w}",[]).extend(d6)
    assert max(discrepancies)<2e-6
    out.update(folds=detail,independent_scores=len(discrepancies),max_abs_score_error=float(max(discrepancies)),
               d6_macro_branch_rmse={k:float(np.mean(v)) for k,v in rows.items()},
               d6_clones={k:len(v) for k,v in rows.items()})
    # Replay predict on test origins with the complete label field physically removed.
    with np.load("artifacts/fold0.npz") as d:
        np.savez_compressed("artifacts/unlabeled.npz",**{k:d[k] for k in d.files if k!="target"})
    cmd=[sys.executable,"train_panel.py","predict","artifacts/unlabeled.npz","artifacts/0-lowrank-0.5.pt",
         "--device","cuda","--predictions","artifacts/unlabeled-pred.npz"]
    subprocess.run(cmd,check=True)
    with np.load("artifacts/unlabeled-pred.npz") as a,np.load("artifacts/0-lowrank-0.5.npz") as b:
        np.testing.assert_array_equal(a["prediction"],b["prediction"])
    out["labels_removed_predict_exact"]=True
    # Repeat a complete fit after replacing all observed and missing held-out labels.
    with np.load("artifacts/fold0.npz") as d:
        poisoned = {k:d[k] for k in d.files}
    poisoned["target"][poisoned["split"]=="test"] = -70000.
    np.savez_compressed("artifacts/replaced-labels.npz",**poisoned)
    subprocess.run([sys.executable,"train_panel.py","fit","artifacts/replaced-labels.npz",
                    "artifacts/replaced-fit.pt","--operator","lowrank","--branch","0.5",
                    "--interaction","0.5","--config","config.json","--comparison","paths",
                    "--steps","24","--device","cuda"],check=True)
    def weights(path):
        return torch.load(path,weights_only=True,map_location="cpu")["weights"]
    original=weights("artifacts/0-lowrank-0.5.pt")
    refit=weights("artifacts/replaced-fit.pt")
    assert original.keys()==refit.keys() and all(torch.equal(v,refit[k]) for k,v in original.items())
    out["heldout_labels_replaced_refit_equal_weight_arrays"]=len(original)
    Path("verification.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out))


if __name__=="__main__":
    main()
