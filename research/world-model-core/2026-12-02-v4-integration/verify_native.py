"""Verify sci-Plex3 branch coverage and the zero predictor from the original measured wells."""
import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import torch


ARCHIVE = Path("/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-core-integration")
ROLES = ("train", "val", "test")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as d:
        return {key: d[key] for key in d.files}


def load_json(path):
    return json.loads(path.read_bytes())


def check_panel(wells, indices, native):
    d = load_npz(wells)
    panel = load_npz(native/"group-wells.npz")
    receipt = load_json(native/"panel.json")
    assert digest(wells) == receipt["input_sha256"] and digest(native/"group-wells.npz") == receipt["archive_sha256"]
    for key in set(d)-{"protocol","split"}:
        np.testing.assert_array_equal(d[key],panel[key],err_msg=key)
    assert panel["protocol"].item() == "group" and len(d["target_id"]) == len(set(d["target_id"])) == 487
    np.testing.assert_array_equal(panel["trajectory_id"],d["target_id"])
    assert not panel["step_index"].any()
    g, bg, hours = (d[k] for k in ("group_id","background_id","elapsed_hours"))
    groups = defaultdict(set)
    for group, cell_line, duration in zip(g,bg,hours):
        groups[cell_line,duration].add(group)
    roles = {}
    for units in groups.values():
        ordered = sorted(units,key=lambda key:sha256(f"v4-native/{key}".encode()).hexdigest())
        for i,group in enumerate(ordered):
            assert group not in roles
            roles[group] = ("train","train","train","val","test")[i%5]
    split = np.array([roles[group] for group in g])
    np.testing.assert_array_equal(split,panel["split"])
    raw = load_npz(indices)
    shared = set()
    for role in ROLES:
        ix = np.flatnonzero(split == role)
        cells = {int(v) for field in ("sources","targets") for v in raw[field][ix].ravel()}
        assert cells.isdisjoint(shared)
        shared.update(cells)
        assert receipt["roles"][role] == dict(wells=len(ix),physical_control_groups=len(set(g[ix])),
                                               unique_source_or_target_cells=len(cells))
    assert receipt["wells"] == len(g) and receipt["cross_role_shared_raw_cells"] == 0
    assert d["source_kind"].item() == receipt["source"] == "contemporaneous_control"
    assert d["observation_unit"].item() == receipt["observation_unit"] == "cell"
    return panel,receipt


def schedule_keys(d):
    fields = sorted(k for k in d if k.startswith("action_") and k.endswith("_x"))
    actions = []
    for i,event in enumerate(d["event"]):
        active = d["active"][i]
        values = []
        for key in fields:
            mask = d[key[:-2]+"_mask"][i] & active
            values.extend((np.where(mask,d[key][i],0),mask.astype(np.float32)))
        dose = torch.tensor(d["intensity"][i] if active else 0.,dtype=torch.float32).log1p().item()
        values.append(np.array([dose,active],np.float32))
        actions.append((int(event),str(d["condition_id"][i]),np.concatenate(values).tobytes()))
    return actions


def branch_pairs(d,role):
    """Enumerate prefixes with common source, measured context, time grid and gene support."""
    recipes = schedule_keys(d)
    by_path = defaultdict(list)
    for i in np.flatnonzero(d["split"] == role):
        by_path[d["trajectory_id"][i]].append(i)
    # Each original panel here has full coverage and no variable-valued query context or clock.
    assert all(d[k].all() for k in ("source_valid","target_valid","source_observed","target_observed"))
    assert not any(k in d for k in ("context_x","coords","source_time_hours"))
    strata, npaths = defaultdict(list), defaultdict(int)
    seen = set()
    for path, rows in by_path.items():
        rows.sort(key=lambda i:d["step_index"][i])
        np.testing.assert_array_equal(d["step_index"][rows],np.arange(len(rows)))
        first = rows[0]
        source, group = d["source_id"][first],d["group_id"][first]
        # Identical raw observations imply identical sampling with the production source-ID seed.
        origin = (source,group,sha256(d["source_x"][first].tobytes()).digest())
        for h in range(1,len(rows)+1):
            ix = rows[:h]
            design = (tuple(d["background_id"][ix]),tuple(d["elapsed_hours"][ix]))
            schedule = tuple(recipes[i] for i in ix)
            unique = (origin,design,schedule,tuple(d["target_id"][ix]))
            if unique in seen:
                continue
            seen.add(unique)
            strata[h,origin,design].append((schedule,path,ix[-1]))
            npaths[h] += 1
    pairs = defaultdict(dict)
    for (h,origin,design), candidates in strata.items():
        for left,right in combinations(sorted(candidates),2):
            a, p, i = left
            b, q, j = right
            if a == b or d["target_id"][i] == d["target_id"][j]:
                continue
            key = str(d["target_id"][i]),str(d["target_id"][j]),str(p),str(q)
            assert key not in pairs[h]
            pairs[h][key] = dict(group=origin[1], start=origin[0], rows=(i,j), recipe=(design,a,b),
                                 first=next(n for n,(u,v) in enumerate(zip(a,b),1) if u!=v))
    return npaths,pairs


def check_rows(report,paths,pairs):
    assert report["split"] == "test" and set(map(int,report["horizons"])) == set(paths)
    out = {}
    for h,npaths in paths.items():
        b = report["horizons"][str(h)]["branches"]
        expected = pairs[h]
        rows = b["residual"]["rows"]
        assert npaths == b["candidate_paths"] and len(expected) == b["pairs"] == len(rows)
        seen = set()
        for row in rows:
            key = (*row["target_ids"],*row["trajectories"])
            assert key not in seen
            seen.add(key)
            p = expected[key]
            assert row["group"] == p["group"] and row["start_id"] == p["start"]
            assert row["first_differing_step"] == p["first"] and row["shared_prefix_steps"] == p["first"]-1
        strict = sum(v["first"] == h for v in expected.values()) if h>1 else 0
        assert b["last_action_after_shared_prefix"]["pairs"] == strict == 0
        out[str(h)] = dict(paths=npaths, pairs=len(expected), strict_last_action_pairs=strict)
    return out


def native_scores(cp, d, report, npaths, held, train):
    check_rows(report,npaths,held)
    keys = {pair["recipe"] for pair in train[1].values()}
    supported = [v for v in held[1].values() if v["recipe"] in keys]
    assert not supported
    np.testing.assert_array_equal(cp["schema"]["feature_names"],d["feature_names"])
    mean = np.array(cp["stats"]["mean"],dtype=np.float32)
    std = np.array(cp["stats"]["std"],dtype=np.float32)
    assert len(mean) == len(std) == 64 and (std > 0).all()
    b = report["horizons"]["1"]["branches"]
    assert b["groups"] == len({v["group"] for v in held[1].values()})
    assert all(r["status"] == "no_matching_training_contrast" and
               r["measured_genes"] == 64 and r["training_groups"] == r["supported_genes"] == 0
               for r in b["residual"]["rows"])
    by_group = defaultdict(list)
    contrasts = sha256()
    for key, row in sorted(held[1].items()):
        i,j = row["rows"]
        # Each real well is represented by ten measured cells over the same 64 genes.
        a = (d["target_x"][i,d["target_valid"][i]].mean(0)-mean)/std
        other = (d["target_x"][j,d["target_valid"][j]].mean(0)-mean)/std
        delta = a-other
        contrasts.update(json.dumps(key,ensure_ascii=False).encode()+b"\0"+delta.astype("<f4").tobytes())
        by_group[row["group"]].append(float(np.sqrt(np.mean(delta.astype(float)**2))))
    groups = {k:dict(pairs=len(v), zero_rmse=float(np.mean(v))) for k,v in sorted(by_group.items())}
    score = np.mean([a["zero_rmse"] for a in groups.values()]).item()
    np.testing.assert_allclose(score,b["zero"],atol=8e-8,rtol=0)
    for method in ("open","direct"):
        control = b["controls"][method]
        assert control["pairs"] == b["pairs"] and control["groups"] == b["groups"]
        np.testing.assert_allclose(control["method_rmse"],b[method])
        np.testing.assert_allclose(control["open_rmse"],b["open"])
    assert all(r["pairs"] == 0 for r in b["residual"]["comparisons"].values())
    assert b["controls"]["predicted_state_swap"]["pairs"] == b["controls"]["measured_restart"]["pairs"] == 0
    return dict(branch_pairs=len(held[1]), training_supported_pairs=len(supported), zero_rmse=score,
                reported_open=b["open"], reported_direct=b["direct"], groups=groups,
                ordered_contrasts_sha256=contrasts.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=Path("native"))
    parser.add_argument("--archive", type=Path, default=ARCHIVE, help="Original core-integration research directory")
    parser.add_argument("--write",type=Path)
    args = parser.parse_args()
    native,archive = args.native,args.archive
    wells, indices = archive/"drug/wells.npz", archive/"drug/raw-indices.npz"
    d,receipt = check_panel(wells,indices,native)
    assert receipt["matched_test_group_contrasts"] == receipt["test_groups_with_train_contrast"] == 0
    paths, held = branch_pairs(d,"test")
    _, train = branch_pairs(d,"train")
    output = dict(wells=receipt["wells"], roles=receipt["roles"], raw_cell_overlap=0,
                  inputs=dict(wells=digest(wells), raw_indices=digest(indices), group_wells=receipt["archive_sha256"]),
                  seeds={}, historical={})
    for seed in (19,43):
        path = native/f"native-{seed}.pt"
        report = native/f"eval-{seed}.json"
        cp = torch.load(path,map_location="cpu",weights_only=True)
        assert cp["format"] == "lcwm.world.v5" and cp["stage"] == "endpoint" and cp["software_version"] == "4.0.0"
        assert cp["train_config"]["seed"] == seed and cp["train_config"]["steps"] == 72
        assert cp["archive_hash"] == receipt["archive_sha256"]
        for split in ("train","val"):
            assert set(cp[split+"_groups"]) == set(d["group_id"][d["split"] == split])
        result = native_scores(cp,d,load_json(report),paths,held,train)
        output["seeds"][str(seed)] = {**result,"checkpoint_sha256":digest(path),"evaluation_sha256":digest(report)}
    assert output["seeds"]["19"]["ordered_contrasts_sha256"] == output["seeds"]["43"]["ordered_contrasts_sha256"]
    for label, original in (("jerber",archive/"production/inputs/edges.npz"),("a549",archive/"drug/chains.npz")):
        report = native/f"{label}.json"
        by_horizon = check_rows(load_json(report),*branch_pairs(load_npz(original),"test"))
        output["historical"][label] = dict(horizons=by_horizon, archive_sha256=digest(original), evaluation_sha256=digest(report))
    document = json.dumps(output,indent=2,allow_nan=False)
    if args.write:
        args.write.write_text(document+"\n",encoding="utf8")
    print(document)


if __name__ == "__main__":
    main()
