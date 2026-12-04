"""Prepare fixed RNA-only pretraining and strict paired culture holdouts."""
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.world.training import file_hash


STUDIES = {"cuomo": ("cuomo", ("day0", "day1", "day2"), (0, 24, 48)),
           "jerber": ("jerber_cp10k", ("D11", "D30", "D52"), (264, 720, 1248))}
GENES, CAP, MIN_CELLS, FOLDS = 128, 24, 10, 5


def order(value):
    return hashlib.sha256(str(value).encode()).digest()


def static_panel(atlas, columns, common):
    samples, role, donors = (atlas[key] for key in ("sample", "role", "donor"))
    x, valid, groups, roles, ids, provenance = [], [], [], [], [], []
    for sample in sorted(set(samples)):
        indices = np.flatnonzero(samples == sample)
        donor = np.unique(donors[indices]).item()
        split = np.unique(role[indices]).item()
        for j in range(0, len(indices), CAP):
            rows = indices[j:j+CAP]
            bag = np.zeros((CAP, GENES), dtype=np.float32)
            bag[:len(rows)] = atlas["x"][np.ix_(rows, columns)]
            x.append(bag)
            valid.append(np.arange(CAP) < len(rows))
            groups.append("Tabula/" + donor)
            roles.append(split)
            ids.append(f"Tabula/{sample}/{j//CAP}")
            provenance.extend(atlas["row"][rows].tolist())
    assert len(provenance) == len(set(provenance)) == len(role)
    return dict(common, source_x=x, source_valid=valid, group_id=groups, source_id=ids, split=roles,
                source_observed=np.ones((len(x), GENES), bool)), dict(cells={s:int((role==s).sum()) for s in np.unique(role)},
                donors={s:len(set(donors[role==s])) for s in np.unique(role)})


def study_panel(path, days, hours, genes, study):
    donor, culture, day, source_genes = (np.load(path / (name + ".npy")) for name in ("donor", "group", "stage", "genes"))
    lookup = {name:i for i,name in enumerate(source_genes)}
    columns = [lookup[name] for name in genes]
    expression = np.load(path / "x.npy", mmap_mode="r")
    rows = defaultdict(list)
    for i, (d, c, t) in enumerate(zip(donor, culture, day)):
        if t in days:
            rows[str(d), str(c), str(t)].append(i)
    keys = sorted({(d,c) for d,c,t in rows if all(len(rows.get((d,c,s), ())) >= MIN_CELLS for s in days)})
    draw = np.zeros((len(keys),3,CAP,GENES), dtype=np.float32)
    keep = np.zeros(draw.shape[:-1], bool)
    full = np.empty((len(keys),3,GENES), dtype=np.float64)
    counts = np.empty((len(keys),3), dtype=np.int64)
    sampled = np.full(keep.shape,-1,dtype=np.int64)
    for k,(d,c) in enumerate(keys):
        for t, day_name in enumerate(days):
            ix = np.array(rows[d,c,day_name])
            # Cuomo source represents normalized expression in log2, Jerber stores natural log.
            values = np.asarray(expression[np.ix_(ix,columns)], dtype=np.float32)
            if study == "cuomo":
                values *= np.log(2)
            take = np.linspace(0,len(ix)-1,min(CAP,len(ix)),dtype=int)
            draw[k,t,:len(take)] = values[take]
            keep[k,t,:len(take)] = True
            sampled[k,t,:len(take)] = ix[take]
            counts[k,t] = len(ix)
            full[k,t] = values.mean(0,dtype=np.float64)
    assert np.isfinite(draw).all()
    return dict(donor=np.array([k[0] for k in keys]), culture=np.array([k[1] for k in keys]),
                draw=draw, keep=keep, full=full, counts=counts, sampled=sampled, hours=np.array(hours,dtype="f4"))


def splits(panel):
    donor, culture = panel["donor"], panel["culture"]
    group = sorted(set(culture),key=order)
    for f, held in enumerate(np.array_split(group,FOLDS)):
        test = np.isin(culture,held)
        eligible = ~np.isin(donor,donor[test]) & ~test
        # Use a whole additional culture/pool for validation; choose from metadata only.
        candidates = []
        for val_group in sorted(set(culture[eligible]),key=order):
            val = eligible & (culture==val_group)
            train = eligible & ~val & ~np.isin(donor,donor[val])
            if val.sum() >= 3 and train.sum() >= 12:
                candidates.append((val_group,train,val))
        if not candidates:
            raise ValueError(f"fold {f} has no viable independent validation group")
        _,train,val = candidates[f % len(candidates)]
        sets = [np.flatnonzero(mask) for mask in (train,val,test)]
        for entity in (donor,culture):
            identities = [set(entity[ix]) for ix in sets]
            assert sum(map(len,identities)) == len(set.union(*identities))
        yield sets


def archive(common, panel, assignment, study):
    rows = np.concatenate(assignment)
    roles = np.repeat(["train","val","test"], [len(i)*2 for i in assignment])
    t = np.tile([0,1], len(rows))
    r = np.repeat(rows, 2)
    hours = panel["hours"]
    n = len(r)
    group = np.char.add(study+"/",panel["donor"][r])
    ids = np.array([f"{g}/{panel['culture'][i]}" for g,i in zip(group,r)])
    return dict(common, source_x=panel["draw"][r,t], target_x=panel["draw"][r,t+1],
                source_valid=panel["keep"][r,t], target_valid=panel["keep"][r,t+1],
                source_observed=np.ones((n,GENES),bool), target_observed=np.ones((n,GENES),bool),
                group_id=group, split=roles, trajectory_id=ids, step_index=t,
                source_id=np.array([f"{k}/{hours[j]}" for k,j in zip(ids,t)]),
                target_id=np.array([f"{k}/{hours[j+1]}" for k,j in zip(ids,t)]),
                source_time_hours=hours[t], elapsed_hours=np.diff(hours)[t], event=np.zeros(n,dtype="i8"),
                source_kind=np.array("pretreatment"), endpoint_label=np.array("natural differentiation"),
                protocol=np.array("group"), condition_id=np.full(n,"natural"), family_id=np.full(n,"natural"),
                background_id=np.full(n,study), action_version=np.array("natural-v1"),
                active=np.zeros(n,bool), intensity=np.zeros(n,dtype="f4"))


def main(root, output):
    output.mkdir(exist_ok=True,parents=True)
    atlas = dict(np.load(root/"static.npz",allow_pickle=False))
    intersection = set(atlas["genes"])
    hashes = {"static.npz":file_hash(root/"static.npz")}
    for folder,_,_ in STUDIES.values():
        intersection &= set(np.load(root/folder/"genes.npy")[np.load(root/folder/"observed.npy")])
        for name in ("x","observed","donor","group","stage","genes"):
            f=root/folder/(name+".npy")
            hashes[str(f.relative_to(root))]=file_hash(f)
    available = (atlas["x"][atlas["role"]=="train"]>0).sum(0) >= 64
    genes = np.array(sorted(intersection & set(atlas["genes"][available]),key=order)[:GENES])
    assert len(genes)==GENES
    common=dict(feature_names=genes, expression_unit=np.array("log1p_normalized"),
                observation_unit=np.array("cell"), species=np.array("human"))
    columns = [np.flatnonzero(atlas["genes"]==g).item() for g in genes]
    packed, static_meta = static_panel(atlas, columns, common)
    np.savez_compressed(output/"static.npz",**packed)
    report=dict(static=static_meta,source_sha256=hashes,genes=genes.tolist(),studies={})
    for study,(folder,days,hours) in STUDIES.items():
        panel=study_panel(root/folder, days, hours, genes, study)
        meta=dict(days=days,hours=hours,n_trajectories=len(panel["draw"]),n_cells=int(panel["counts"].sum()),folds=[])
        used=[]
        for f, assignment in enumerate(splits(panel)):
            for split, ix in zip(("train","val","test"), assignment):
                panel[f"{split}_{f}"]=ix
            used.extend(assignment[-1].tolist())
            item={}
            for split,ix in zip(("train","val","test"),assignment):
                item[split]=dict(histories=len(ix),donors=len(set(panel["donor"][ix])),groups=sorted(set(panel["culture"][ix])))
            meta["folds"].append(item)
            np.savez_compressed(output/f"{study}-{f}.npz",**archive(common,panel,assignment,study))
        assert sorted(used)==list(range(meta["n_trajectories"]))
        np.savez_compressed(output/f"{study}.npz",**panel,genes=genes)
        report["studies"][study]=meta
    report["archive_sha256"]={f.name:file_hash(f) for f in sorted(output.glob("*.npz"))}
    (output/"sources.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
