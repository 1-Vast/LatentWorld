"""Strict checkpoint replay and direct scoring from the independent endpoint arrays."""
import itertools
import json

import numpy as np
import torch
from experiment import KINDS, METHOD, MILESTONES, OUT, SEEDS, configure, initialize, panels
from train_panel import forward_panel


def maximum(x):
    return x.abs().max().item()


def initialization(seed):
    left = initialize("mlp",seed)
    right = initialize("attention",seed)
    for key,value in left.state_dict().items():
        if "extra.controller." not in key:
            assert torch.equal(value,right.state_dict()[key]), key
    params = []
    for model in (left,right):
        extra=model.transition.extra
        params.append([sum(v.numel() for v in m.parameters()) for m in (model,extra,extra.controller)])
    assert params[0] == params[1]
    return params[0]


def raw_metrics(fold,pred,ids):
    with np.load(METHOD/"artifacts"/f"fold{fold}.npz") as d:
        test = d["split"].astype(str) == "test"
        np.testing.assert_array_equal(ids,d["population_id"][test])
        # Select the second 48h endpoint and the two sustained-condition arms.
        actual = d["target"][test,1].astype(np.float64)
    p = pred[:,1].astype(np.float64)
    error = (p[:,0]-p[:,1]) - (actual[:,0]-actual[:,1])
    paired = np.isfinite(error).all(axis=-1)
    assert np.all(paired | ~np.isfinite(error).any(axis=-1))
    errors = error[paired]
    scores = {str(name):float(np.sqrt((row**2).mean())) for name,row in zip(ids[paired],errors)}
    interaction = [np.sqrt(np.square(u-v).mean()) for u,v in itertools.combinations(errors,2)]
    return scores, interaction


@torch.no_grad()
def run():
    configure()
    params = [initialization(s) for s in SEEDS]
    assert params[0] == params[1]
    diagnostics = {"identical_shared_initialization_seeds":len(params),"parameters_world_residual_controller":params[0],
                   "checkpoint_replays":0,"reference_contrast_max_abs":0.,"replay_max_abs":0.,
                   "cell_permutation_max_abs":0.,"operator_permutation_max_abs":0.}
    scores, interactions, fold_scores = {}, {}, {}
    strength = {}
    for seed,kind,at in itertools.product(SEEDS,KINDS,MILESTONES):
        key = (seed,kind,at)
        scores[key],interactions[key],fold_scores[key] = {},[],[]
        for f in range(5):
            _,test=panels(f)
            world=initialize(kind,seed)
            tag=OUT/f"{f}-{seed}-{kind}-{at}"
            ck=torch.load(tag.with_suffix(".pt"),map_location="cuda",weights_only=True)
            world.load_state_dict(ck["weights"],strict=True)
            world.eval()
            def predict():
                return forward_panel(world,test,ck["mean"],ck["scale"],"paths")[0]
            p=predict()
            with np.load(tag.with_suffix(".npz")) as a:
                np.testing.assert_array_equal(test.ids,a["ids"])
                err=float(np.max(np.abs(a["prediction"]-p.cpu().numpy())))
                clone,interaction=raw_metrics(f,a["prediction"],a["ids"])
            assert not scores[key].keys() & clone.keys()
            scores[key].update(clone)
            fold_scores[key].append(float(np.mean(list(clone.values()))))
            interactions[key].extend(interaction)
            diagnostics["replay_max_abs"]=max(diagnostics["replay_max_abs"],err)
            perm=torch.arange(test.x.size(1)-1,-1,-1,device="cuda")
            test.x,test.observed,test.valid=test.x[:,perm],test.observed[:,perm],test.valid[:,perm]
            perm_err=maximum(predict()-p)
            diagnostics["cell_permutation_max_abs"]=max(diagnostics["cell_permutation_max_abs"],perm_err)
            tr=world.transition
            m=torch.randn(2,5,world.config.groups,device="cuda")
            ac=torch.randn(2,world.config.action_dim+world.config.width,device="cuda")
            null=tr._program_contrast(tr.self_action,m,ac,ac.clone())
            diagnostics["reference_contrast_max_abs"]=max(diagnostics["reference_contrast_max_abs"],maximum(null))
            equiv=maximum(tr.extra(m.flip(1),ac).flip(1)-tr.extra(m,ac))
            diagnostics["operator_permutation_max_abs"]=max(diagnostics["operator_permutation_max_abs"],equiv)
            ref=ac.clone()
            ref[:,:world.config.action_dim]=0.
            strength.setdefault((kind,at),[]).append(maximum(tr.extra(m,ac)-tr.extra(m,ref)))
            diagnostics["checkpoint_replays"]+=1
    assert diagnostics["replay_max_abs"] < 1e-6
    assert diagnostics["reference_contrast_max_abs"] == 0
    assert max(diagnostics[k] for k in ("cell_permutation_max_abs","operator_permutation_max_abs")) < 1e-5
    diagnostics["min_nonreference_response_random_probe"]={f"{kind}_{at}":min(vals) for (kind,at),vals in strength.items()}
    assert min(diagnostics["min_nonreference_response_random_probe"].values()) > 0
    summary={}
    rng=np.random.default_rng(430)
    for at in MILESTONES:
        out={}
        names=sorted(scores[(71,"mlp",at)])
        assert len(names)==44 and all(set(v)==set(names) for v in scores.values())
        matrices={}
        for kind in KINDS:
            matrices[kind]=np.array([[scores[(s,kind,at)][n] for n in names] for s in SEEDS])
            out[kind]={"mean_clone_rmse_by_seed":matrices[kind].mean(axis=1).tolist(),
                "mean_clone_rmse":float(matrices[kind].mean()),
                "mean_within_fold_pair_interaction_rmse":float(np.mean([interactions[(s,kind,at)] for s in SEEDS])),
                "fold_mean_by_seed":[fold_scores[s,kind,at] for s in SEEDS]}
        delta=(matrices["attention"]-matrices["mlp"]).mean(axis=0)
        b=delta[rng.integers(0,len(names),size=(10000,len(names)))].mean(1)
        fd=np.array(out["attention"]["fold_mean_by_seed"])-np.array(out["mlp"]["fold_mean_by_seed"])
        out.update(attention_minus_mlp_mean=float(delta.mean()),clone_resample_interval=np.quantile(b,[.025,.975]).tolist(),
            attention_improves_clones=int((delta<0).sum()),attention_improves_folds=int((fd.mean(0)<0).sum()),
            heldout_clones=len(delta),distinct_within_fold_pairs=len(interactions[71,"mlp",at]))
        summary[str(at)]=out
    result={"scores":summary,"checks":diagnostics,"cuda_device":torch.cuda.get_device_name()}
    with open("results.json","w") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result))


if __name__ == "__main__":
    run()
