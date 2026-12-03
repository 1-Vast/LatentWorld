"""Replay measured Jerber paths and verify the release without fitting any model."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch


def check_legacy(before, after):
    """Project the new report onto the original keys, preserving array order."""
    count = 0
    def compare(old, new, path):
        nonlocal count
        if isinstance(old, dict):
            for key, value in old.items():
                assert key in new, (path, key)
                compare(value, new[key], f"{path}/{key}")
        elif isinstance(old, list):
            assert isinstance(new, list) and len(old) == len(new), path
            for i, (a, b) in enumerate(zip(old, new)):
                compare(a, b, f"{path}/{i}")
        else:
            assert old == new, (path, old, new)
            count += isinstance(old, (int, float)) and not isinstance(old, bool)
    compare(before, after, "")
    return count


def rmse(residual):
    return float(np.sqrt(np.mean(np.square(residual))))


@torch.no_grad()
def verify(args):
    sys.path.insert(0, str(args.project.resolve()))
    from src.runtime import setup
    from src.world.data import Archive
    from src.world.trajectory import load_stepper
    from src.world.training import file_hash

    before, after = (json.loads(path.read_text()) for path in (args.before,args.after))
    unchanged = check_legacy(before, after)
    device = setup(args.seed, "cpu")
    fitted, cp, stats = load_stepper(args.checkpoint, device)
    fitted.eval()
    arc = Archive(args.data, "endpoint")
    d = arc.data
    assert cp["archive_hash"] == file_hash(args.data)
    assert all(d[k].all() for k in ("source_observed","target_observed","source_valid","target_valid"))
    assert np.all(d["event"] == 0) and not d["active"].any()
    assert set(d["background_id"]) == {"Jerber"} and "coords" not in d and "context_x" not in d
    assert np.isfinite(d["elapsed_hours"]).all() and "evaluation_plate_id" not in d
    assert after["split"] == "test" and set(after["horizons"]) == {"1","2"}
    paths = defaultdict(list)
    for edge, path in enumerate(d["trajectory_id"]):
        paths[str(path)].append(edge)
    assert len(paths) == 150 and arc.n == 300

    def step(edge, need_forecast):
        key = f"{args.seed}/{d['source_id'][edge]}".encode()
        rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
        batch = arc.batch([edge], stats, device, args.cap, rng)
        source = batch["source"]
        initial = source["x"][0,source["valid"][0]].double().mean(0).numpy()
        y = d["target_x"][edge].astype(float).mean(0)
        truth = (y-stats.mean)/stats.std
        if not need_forecast:
            return initial, truth, None
        observed = fitted.world.initial_state(source)
        state = fitted.world.step(observed, fitted.action(batch["condition"]), fitted.reference(batch["condition"]),
                                  elapsed_hours=source["elapsed_hours"], event=source["event"], source_kind="pretreatment")
        cells = fitted.world.decode(state["z"])[0,state["valid"][0]]
        return initial, truth, cells.double().mean(0).numpy()

    train, held = defaultdict(list), {}
    for path, edges in paths.items():
        a,b = sorted(edges, key=lambda e:int(d["step_index"][e]))
        assert tuple(d["step_index"][[a,b]]) == (0,1)
        assert d["target_id"][a] == d["source_id"][b] and d["group_id"][a] == d["group_id"][b]
        role = d["split"][a]
        assert role == d["split"][b]
        if role == "val":
            continue
        group = str(d["group_id"][a])
        dt = tuple(map(float,d["elapsed_hours"][[a,b]]))
        dates = tuple(map(float,d["source_time_hours"][[a,b]])) if "source_time_hours" in d else ()
        assert all(np.isfinite(dates))
        first_key = (dt[0], dates[:1], str(d["condition_id"][a]))
        x, mid, pred = step(a, role == "test")
        if role == "train":
            train[first_key,group].append(mid-x)
            continue
        _, end, restart = step(b, True)
        held[path] = dict(group=group, origin=str(d["source_id"][a]), mid=str(d["source_id"][b]),
                          end_id=str(d["target_id"][b]), first_key=first_key,
                          restart_key=(first_key,dt,dates,str(d["condition_id"][b])),
                          measured=mid-x, predicted=pred-x, end=end, restart=restart)

    new = after["horizons"]["2"]["measured_restart_control"]
    assert new["last_action_after_shared_measured_state"]["candidates"] == 0
    assert "measured_restart_control" not in after["horizons"]["1"]
    output = {r["trajectory"]:r for r in new["endpoints"]["rows"]}
    first = after["first_leg_change"]
    plate = first["within_plate"]
    assert plate["strata"] == plate["rows"] == 0 and plate["r2"] is None
    first_rows = {(r["group"],r["origin"]):r for r in first["rows"]}
    errors, scored = [], {}
    def check(a,b):
        errors.append(abs(float(a)-float(b)))
        assert errors[-1] < 3e-6, (a,b)

    for path,r in held.items():
        ref = np.mean([np.mean(v,axis=0) for (cond,_),v in train.items() if cond==r["first_key"]],axis=0)
        y,p = r["measured"]-ref,r["predicted"]-ref
        frow = first_rows[r["group"],r["origin"]]
        check(rmse(y),frow["common_rmse"])
        check(rmse(y-p),frow["own_rmse"])
        by_group = defaultdict(dict)
        first_peers = defaultdict(dict)
        for other in held.values():
            if other["group"]==r["group"]:
                continue
            if r["first_key"]==other["first_key"] and other["origin"]!=r["origin"]:
                first_peers[other["group"]][other["origin"]] = rmse(other["predicted"]-r["measured"])
            if r["restart_key"]==other["restart_key"] and other["mid"] not in (r["mid"], r["end_id"]):
                by_group[other["group"]][other["mid"]] = rmse(other["restart"]-r["end"])
        if first_peers:
            check(np.mean([np.mean(list(g.values())) for g in first_peers.values()]),frow["swap_rmse"])
        if not by_group:
            continue
        ref_own = rmse(r["restart"]-r["end"])
        ref_wrong = float(np.mean([np.mean(list(g.values())) for g in by_group.values()]))
        row = output[path]
        assert (len(by_group),sum(map(len,by_group.values()))) == (row["donor_groups"],row["donor_observations"])
        check(ref_own,row["own"]); check(ref_wrong,row["swapped"])
        scored[path] = (r["group"],ref_own,ref_wrong)
    groups = {v[0] for v in scored.values()}
    assert set(scored) == set(output) and groups
    assert (len(held),len(scored),len(groups)) == tuple(new["endpoints"][k] for k in ("candidates","eligible","groups"))
    means = [np.mean([np.mean([v[i] for v in scored.values() if v[0]==g]) for g in sorted(groups)]) for i in (1,2)]
    check(means[0],new["endpoints"]["own_rmse"]); check(means[1],new["endpoints"]["swapped_rmse"])
    return dict(archive_sha256=file_hash(args.data),checkpoint_sha256=file_hash(args.checkpoint),
                edges=arc.n,paths=len(paths),held_paths=len(held),matched_paths=len(scored),matched_groups=len(groups),
                historical_numeric_values_identical=unchanged,first_leg_rows=len(first_rows),
                independent_metric_comparisons=len(errors),maximum_absolute_difference=max(errors),
                own_restart_rmse=float(means[0]),swapped_restart_rmse=float(means[1]),
                optional_plate_strata=plate["strata"],changed_final_action_pairs=0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project","checkpoint","data","before","after","out"):
        parser.add_argument("--"+name,required=True,type=Path)
    parser.add_argument("--cap",type=int,default=64)
    parser.add_argument("--seed",type=int,default=7)
    args = parser.parse_args()
    report = verify(args)
    args.out.write_text(json.dumps(report,allow_nan=False,indent=2)+"\n")
    print(json.dumps(report,allow_nan=False))
