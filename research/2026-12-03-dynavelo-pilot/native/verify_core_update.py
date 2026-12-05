"""Recompute native decoded change scores using the published Jerber checkpoint."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def check_existing(before, after, path=()):
    """Require every original key, list index and scalar to remain identical."""
    if isinstance(before, dict):
        assert isinstance(after, dict), path
        return sum(check_existing(v, after[k], path+(k,)) for k,v in before.items())
    if isinstance(before, list):
        assert isinstance(after, list) and len(before)==len(after), path
        return sum(check_existing(v, after[i], path+(i,)) for i,v in enumerate(before))
    assert type(before) is type(after) and before==after, (path, before, after)
    return 1


def rmse(x):
    return float(np.sqrt(np.mean(np.square(x))))


def metrics(p0,p1,x0,x1):
    pred,obs=p1-p0,x1-x0
    pred_norm,obs_norm=np.linalg.norm(pred),np.linalg.norm(obs)
    # This real panel has 64 measured genes and nonzero movements on every path.
    assert pred_norm>0 and obs_norm>0
    return dict(start_rmse=rmse(p0-x0),endpoint_rmse=rmse(p1-x1),
                displacement_rmse=rmse(pred-obs),
                direction_cosine=float(pred@obs/(pred_norm*obs_norm)),
                amplitude_ratio=float(pred_norm/obs_norm))


@torch.no_grad()
def replay(args):
    # --project may point to the release BEFORE this evaluation change. No
    # metric, pooling helper or trajectory evaluator is imported from it.
    sys.path.insert(0, str(args.project.resolve()))
    from src.runtime import setup
    from src.world.data import Archive
    from src.world.trajectory import load_stepper

    device = setup(args.seed, "cpu")
    model, cp, stats = load_stepper(args.checkpoint, device)
    model.eval()
    data_hash = hashlib.sha256(args.data.read_bytes()).hexdigest()
    assert cp["archive_hash"]==data_hash
    archive = Archive(args.data, "endpoint")
    d=archive.data
    assert archive.n==300 and d["source_x"].shape==(300,10,64) and args.cap>=10
    assert all(d[k].all() for k in ("source_observed","target_observed","source_valid","target_valid"))
    assert not d["active"].any() and not d["event"].any()
    paths=defaultdict(list)
    for row in np.flatnonzero(d["split"]=="test"):
        paths[str(d["trajectory_id"][row])].append(row)
    assert len(paths)==7

    def measured(side, row):
        raw=d[side+"_x"][row].astype(np.float64)
        return ((raw-stats.mean)/stats.std).mean(axis=0)

    def decoded(state):
        cells=model.world.decode(state["z"])[0,state["valid"][0]]
        return cells.double().mean(0).cpu().numpy()

    def advance(state, batch):
        src,condition=batch["source"],batch["condition"]
        return model.world.step(state, model.action(condition), model.reference(condition),
                                event=src["event"],elapsed_hours=src["elapsed_hours"])

    records=defaultdict(dict)
    restart_separation=[]
    for path,edges in paths.items():
        first,second=sorted(edges,key=lambda i:int(d["step_index"][i]))
        assert (d["step_index"][first],d["step_index"][second])==(0,1)
        assert (d["elapsed_hours"][first],d["elapsed_hours"][second])==(456,528)
        assert d["target_id"][first]==d["source_id"][second]
        assert d["group_id"][first]==d["group_id"][second]
        np.testing.assert_array_equal(d["target_x"][first], d["source_x"][second])
        queries=[archive.batch([i],stats,device,cap=args.cap) for i in (first,second)]
        initial=model.world.initial_state(queries[0]["source"])
        mid=advance(initial,queries[0])
        end=advance(mid,queries[1])
        p0,p1,p2=map(decoded,(initial,mid,end))
        x0,x1,x2=measured("source",first),measured("source",second),measured("target",second)
        group=str(d["group_id"][first])
        assert group not in {g for g,_ in records[1]}
        records[1][group,path]=dict(interval=metrics(p0,p1,x0,x1),from_origin=metrics(p0,p1,x0,x1))
        records[2][group,path]=dict(interval=metrics(p1,p2,x1,x2),from_origin=metrics(p0,p2,x0,x2))
        measured_mid=model.world.initial_state(queries[1]["source"])
        restart0=decoded(measured_mid)
        restart1=decoded(advance(measured_mid,queries[1]))
        restart_separation.append((rmse(p1-restart0),rmse((p2-p1)-(restart1-restart0))))
    assert len(records[2])==7 and np.min(restart_separation)>1e-7
    return records, np.mean(restart_separation,axis=0), data_hash


def verify(args):
    before,after=(json.loads(p.read_text()) for p in (args.before,args.after))
    legacy=check_existing(before, after)
    assert after["split"]=="test" and set(after["horizons"])=={"1","2"}
    expected,separation,digest=replay(args)
    errors=[]
    coverage_checks=0
    table={}

    def check(value,reference):
        assert np.isfinite(value) and abs(value-reference)<3e-6,(value,reference)
        errors.append(abs(value-reference))

    for horizon,by_path in expected.items():
        rows=[row for row in after["rows"] if row["horizon"]==horizon]
        assert {(r["group"],r["trajectory"]) for r in rows}==set(by_path) and len(rows)==len(by_path)
        part=after["horizons"][str(horizon)]["observed_dynamics"]
        table[str(horizon)]={}
        for window in ("interval","from_origin"):
            grouped=defaultdict(list)
            for row in rows:
                model=row["observed_dynamics"][window]
                reference=by_path[row["group"],row["trajectory"]][window]
                assert model["genes"]==64
                coverage_checks+=1
                for metric,value in reference.items():
                    check(model[metric],value)
                grouped[row["group"]].append(reference)
            means={}
            for metric in reference:
                means[metric]=float(np.mean([np.mean([row[metric] for row in group]) for group in grouped.values()]))
                result=part[window][metric]
                for field in ("paths","origins","groups"):
                    assert result[field]==7,(window,metric,field,result[field])
                    coverage_checks+=1
                check(result["group_macro"],means[metric])
            table[str(horizon)][window]=means
    return dict(archive_sha256=digest,checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
                held_paths=7,held_donors=7,legacy_scalars_identical=legacy,
                metric_checks=len(errors),coverage_checks=coverage_checks,
                max_absolute_difference=float(max(errors)),
                open_vs_reencoded_measured_midpoint_rms=float(separation[0]),
                open_vs_measured_restart_second_change_rms=float(separation[1]),
                independent_scores=table)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("project","checkpoint","data","before","after","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--cap",type=int,default=64)
    parser.add_argument("--seed",type=int,default=7)
    args=parser.parse_args()
    result=verify(args)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
