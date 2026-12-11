"""Thirty sequential comparisons per route, frozen before the common outer evaluation."""
import argparse
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from world import Config, State, World, centers, fit


DIGEST = "853f3eab60a2a0f1fed28ef7529335fb4d5542f86e5a132fcb27fbe7adfa5719"
DATA = Path("/root/autodl-tmp/lcw_stage3_evidence_20261202c/inputs/eval-panel.npz")
PREVIOUS = Path("/root/autodl-tmp/lcw_response_memory_20261202/clones-final")
ROUNDS = [
    ("rank", 10), ("ridge", 2.0), ("gain", .40), ("robust", .50), ("scale_power", .5),
    ("scale_floor", .8), ("carry", .35), ("arm_feature", .5), ("horizon_feature", .55),
    ("stage_feature", .55), ("mid_basis", 1.6), ("end_basis", 1.0), ("long_weight", .55),
    ("paired_weight", 2.0), ("soft_clip", .35), ("whiten", .6), ("robust_fit", .5),
    ("contrast_weight", 1.0), ("tail_shrink", .65), ("early_weight", .55),
    ("source_count", 1.5), ("target_count", 1.5), ("crossfit", 1.0),
    ("curvature", .4), ("rank", 4), ("ridge", 6.0), ("gain", .15), ("robust", 1.0),
    ("scale_power", .85), ("contrast_basis", 1.0),
]


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def panel(path):
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Frozen panel checksum mismatch")
    with np.load(path, allow_pickle=False) as f:
        count = f["count"]
        mid, end = (count[:, 1:3] > 0).all(1), (count[:, 3:5] > 0).all(1)
        keep = (count[:, 0] > 0) & (mid | end)
        ids, mid, end = f["clone"][keep], mid[keep], end[keep]
        folds = np.zeros(len(ids), int)
        for key in np.unique(2*mid + end):
            rows = np.flatnonzero((2*mid + end) == key)
            rows = sorted(rows, key=lambda i: sha256(f"v4-outer/{ids[i]}".encode()).digest())
            folds[rows] = np.arange(len(rows)) % 5
        assert (len(ids), mid.sum(), end.sum(), (mid & end).sum()) == (143, 114, 44, 15)
        return ids, f["x"][keep].astype(float), count[keep], f["gene"], f["arms"], folds, mid, end


def error(prediction, truth):
    return np.sqrt(np.mean((prediction-truth)**2, axis=-1))


def contrast(pair):
    return pair[:, 0] - pair[:, 1]


def branches(world, origin, route):
    steps = (48, 48) if route == "open" else (96,)
    return np.stack([world.rollout(origin, arm, steps) for arm in (0, 1)], axis=1)


def paired(d):
    d = d[np.isfinite(d)]
    rng = np.random.default_rng(7262)
    return dict(n=len(d), difference=float(d.mean()), wins=int((d < -1e-10).sum()),
                ci95=np.percentile(rng.choice(d,(5000,len(d)),replace=True).mean(1),[2.5,97.5]).tolist())


def develop(x, counts, genes, arms, ids, folds, end, fold, route, out):
    train, dev = (folds != fold) & (folds != (fold+1)%5), (folds == (fold+1)%5) & end
    truth = contrast(x[dev, 3:5])
    def forecast(config):
        world = fit(x[train], counts[train], genes, arms, config)
        return contrast(branches(world, x[dev, 0], route))
    best = Config()
    pred = forecast(best)
    trace = []
    variants = {"v0": pred.copy(), "truth": truth, "id": ids[dev], "training_id": ids[train]}
    for i, (key, value) in enumerate(ROUNDS, 1):
        candidate = replace(best, **{key: value})
        new = forecast(candidate)
        activity = float(np.max(np.abs(new-pred)))
        old_err, new_err = (float(error(p,truth).mean()) for p in (pred,new))
        if not np.isfinite(new_err) or activity <= 1e-12:
            raise ValueError((fold,route,i,key,activity,new_err))
        accept = new_err < old_err - 1e-12
        trace.append(dict(round=i, key=key, value=value, parent=old_err, proposal=new_err,
                          change=activity, accepted=accept))
        variants[f"r{i:02d}"] = new
        if accept:
            best, pred = candidate, new
    np.savez_compressed(out/f"{route}-development.npz", **variants)
    dump(out/f"{route}-trace.json", trace)
    return best, trace


def wrong(predictions, truth):
    # Rows are recipient clones, columns are donor clones.
    mat = error(predictions,truth[:, None])
    np.fill_diagonal(mat, np.nan)
    return np.nanmean(mat, axis=1)


def fold_scores(a):
    d = {}
    for k in ("open","direct","mean","geomed","reference","direct_same","v0",
              "previous_open","previous_direct","no_first_update","ridge"):
        d[k] = error(a[k], a["truth"])
    d["swap_update"] = wrong(a["swapped_updates"], a["truth"])
    d["swap_whole"] = wrong(a["swapped_mid"], a["truth"])
    d["mid"] = error(a["first"], a["truth4"])
    d["mid_ref"] = error(a["ref4"], a["truth4"])
    d["mid_mean"] = error(a["mean4"], a["truth4"])
    d["mid_swap"] = wrong(np.broadcast_to(a["first"], (len(a["first"]),*a["first"].shape)), a["truth4"])
    for k in ("branch_open","branch_direct","branch_reference","branch_mean","branch_geomed"):
        d[k] = error(a[k], a["rna6"]).mean(1)
    h = a["has_middle"]
    for k in ("observed","open","reference","teacher"):
        d[k+"_complete"] = error(a[k][h], a["truth"][h])
    return d


def independent_ridge(train_x, y, query):
    scale = np.maximum(train_x.std(0),.05)
    mean = train_x.mean(0)
    z = (train_x - mean) / scale
    k = z @ z.T / z.shape[1]
    return y.mean(0) + ((query-mean)/scale) @ z.T / z.shape[1] @ np.linalg.solve(k + 4*np.eye(len(k)), y-y.mean(0))


def evaluate(x,counts,genes,arms,ids,folds,mid,end,fold,configs,out,previous):
    train, test, test4 = folds != fold, (folds == fold) & end, (folds == fold) & mid
    observed_train = train & mid & end
    t = x[test,0]
    real = contrast(x[test,3:5])
    d = dict(ids=ids[test], ids4=ids[test4], training_ids=ids[train], genes=genes, truth=real,
             truth4=contrast(x[test4,1:3]), rna6=x[test,3:5], origin=t, has_middle=mid[test])
    for route in ("open","direct"):
        model = fit(x[train],counts[train],genes,arms,configs[route])
        model.save(out/f"{route}.npz")
        replay=World.load(out/f"{route}.npz")
        b=branches(replay,t,route)
        np.testing.assert_array_equal(b,branches(model,t,route))
        d[route], d["branch_"+route] = contrast(b), b
        if route == "open":
            w = replay
    for k,ref in [("mean",centers(x[train],mid[train],end[train],0.0)),
                  ("geomed",centers(x[train],mid[train],end[train],1.0)),
                  ("reference",w.arrays["reference"])]:
        d["branch_"+k] = np.broadcast_to(ref[2],d["rna6"].shape)
        d[k] = contrast(d["branch_"+k])
    d["direct_same"] = contrast(branches(w,t,"direct"))
    d["v0"] = contrast(branches(fit(x[train],counts[train],genes,arms,Config()),t,"open"))
    old = np.load(previous/f"fold{fold}"/"test.npz",allow_pickle=False)
    np.testing.assert_array_equal(old["ids"], ids[test])
    np.testing.assert_array_equal(old["genes"], genes)
    np.testing.assert_array_equal(old["y"], real)
    d["previous_open"],d["previous_direct"],d["ridge"] = old["open"],old["direct"],old["ridge"]
    old.close()
    d["first"]=contrast(np.stack([w.rollout(x[test4,0],arm,(48,)) for arm in (0,1)],axis=1))
    d["ref4"]=np.broadcast_to(w.arrays["reference"][1,0]-w.arrays["reference"][1,1],d["truth4"].shape)
    d["mean4"]=np.broadcast_to(contrast(x[train & mid,1:3]).mean(0),d["truth4"].shape)
    z0=w.initial_state(t).latent
    z4=np.stack([w.step(State(z0,48,None),arm,48).latent for arm in (0,1)],axis=1)
    def continue_from(latents):
        return contrast(np.stack([w.decode(w.step(State(latents[:,arm],96,arm),arm,48))
                                  for arm in (0,1)],axis=1))
    d["no_first_update"] = continue_from(np.repeat(z0[:,None],2,axis=1))
    d["swapped_updates"] = np.stack([continue_from(z0[:,None] + (z4[j] - z0[j]))
                                     for j in range(len(t))],axis=1)
    d["swapped_mid"] = np.stack([continue_from(np.broadcast_to(z4[j],z4.shape))
                                 for j in range(len(t))],axis=1)
    np.testing.assert_allclose(d["swapped_updates"][np.arange(len(t)),np.arange(len(t))],d["open"],atol=1e-12)
    h = mid[test]
    d["observed"] = np.full_like(real,np.nan)
    d["observed"][h] = continue_from(np.stack([w.encode(x[test,1+arm][h],1,arm) for arm in (0,1)],axis=1))
    d["teacher"]=np.full_like(real,np.nan)
    d["teacher"][h]=independent_ridge(contrast(x[observed_train,1:3]),contrast(x[observed_train,3:5]),
                                      contrast(x[test][h,1:3]))
    np.savez_compressed(out/"held.npz",**d)
    return fold_scores(d)


def run(args):
    ids,x,counts,genes,arms,folds,mid,end=panel(args.data)
    args.out.mkdir(exist_ok=True, parents=True)
    configs, traces = {}, {}
    for f in range(5):
        out=args.out/f"fold{f}"
        out.mkdir(exist_ok=True)
        configs[f],traces[f]={},{}
        for route in ("open","direct"):
            configs[f][route],traces[f][route]=develop(x,counts,genes,arms,ids,folds,end,f,route,out)
        print("developed",f,flush=True)
    dump(args.out/"frozen.json",{f:{k:asdict(c) for k,c in v.items()} for f,v in configs.items()})
    dump(args.out/"iterations.json",traces)
    grouped=[evaluate(x,counts,genes,arms,ids,folds,mid,end,f,configs[f],args.out/f"fold{f}",args.previous)
             for f in range(5)]
    losses={k:np.concatenate([row[k] for row in grouped]) for k in grouped[0]}
    comparisons={k:paired(losses["open"]-losses[k]) for k in
                 ("direct","mean","geomed","reference","v0","previous_open","direct_same","swap_update","swap_whole","no_first_update","ridge")}
    for a,b in (("mid","mid_ref"),("mid","mid_swap"),("mid","mid_mean"),("branch_open","branch_reference"),
                ("branch_open","branch_geomed"),("observed_complete","open_complete")):
        comparisons[a+"-"+b]=paired(losses[a]-losses[b])
    scores=dict(unit_counts={"start":len(ids),"d4":int(mid.sum()),"d6":int(end.sum()),"complete":int((mid&end).sum())},
                means={k:float(v.mean()) for k,v in losses.items()}, paired=comparisons,
                by_fold=[{k:float(v.mean()) for k,v in row.items()} for row in grouped],
                source_sha256=DIGEST,train_script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                world_script_sha256=sha256(Path(__file__).with_name("world.py").read_bytes()).hexdigest())
    dump(args.out/"scores.json",scores)
    print(json.dumps(scores["means"]),flush=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=DATA)
    p.add_argument("--previous",type=Path,default=PREVIOUS)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
