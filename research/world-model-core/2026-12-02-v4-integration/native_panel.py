"""Build a group-held native single-exposure evaluation from archived measured wells."""
import argparse
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wells", type=Path, required=True)
    parser.add_argument("--indices", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with np.load(args.wells) as f:
        data = {k: f[k] for k in f.files}
    group, bg, hours = (data[k] for k in ("group_id", "background_id", "elapsed_hours"))
    source, target = (data[k] for k in ("source_id", "target_id"))
    assert len(set(target)) == len(target) and len(set(group)) == len(set(source))
    role = np.full(len(group), "train", dtype="U5")
    for background, duration in sorted(set(zip(bg, hours))):
        block = (bg == background) & (hours == duration)
        ids = sorted(set(group[block]), key=lambda g: hashlib.sha256(("v4-native/"+g).encode()).digest())
        role[block & np.isin(group, ids[3::5])] = "val"
        role[block & np.isin(group, ids[4::5])] = "test"
    with np.load(args.indices) as f:
        cells = [set(f["sources"][role==r].ravel()) | set(f["targets"][role==r].ravel())
                 for r in ("train", "val", "test")]
    assert all(not (a & b) for a,b in combinations(cells,2))
    data.update(protocol=np.array("group"), split=role, trajectory_id=target.copy(),
                step_index=np.zeros(len(role), dtype=np.int64))
    for g in np.unique(group):
        ix = np.flatnonzero(group == g)
        assert np.all(data["source_x"][ix] == data["source_x"][ix[:1]])
    np.savez_compressed(args.out/"group-wells.npz", **data)
    strata = {r:{} for r in ("train","val","test")}
    for g in np.unique(group):
        ix = np.flatnonzero(group == g)
        for i,j in combinations(ix,2):
            recipe = lambda k: (str(data["condition_id"][k]),float(data["intensity"][k]))
            key = (str(bg[i]),float(hours[i]),*sorted((recipe(i),recipe(j))))
            strata[role[i]].setdefault(key,set()).add(g)
    covered = set(strata["train"]) & set(strata["test"])
    receipt = dict(wells=len(group), source="contemporaneous_control", observation_unit="cell",
                   input_sha256=hashlib.sha256(args.wells.read_bytes()).hexdigest(),
                   archive_sha256=hashlib.sha256((args.out/"group-wells.npz").read_bytes()).hexdigest(),
                   roles={r:dict(wells=int((role==r).sum()),physical_control_groups=len(set(group[role==r])),
                                 unique_source_or_target_cells=len(cells[i])) for i,r in enumerate(strata)},
                   matched_test_group_contrasts=sum(len(strata["test"][key]) for key in covered),
                   test_groups_with_train_contrast=len(set().union(*(strata["test"][k] for k in covered))),
                   cross_role_shared_raw_cells=0)
    (args.out/"panel.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(receipt)


if __name__ == "__main__":
    main()
