"""Build native Stage 1B archives from observed human differentiation trajectories."""
import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def digest(path, algorithm="sha256"):
    state = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4194304), b""):
            state.update(block)
    return state.hexdigest()


def rank(label):
    return hashlib.sha256(("lcw-temporal-v1/" + label).encode()).hexdigest()


def read_metadata(jerber, cuomo):
    with h5py.File(jerber) as f:
        obs = f["obs"][:]
        def column(name):
            return f["uns/" + name + "_categories"].asstr()[:][obs[name]]
        rows = pd.DataFrame(dict(cell=obs["index"].astype(str), line=column("donor_id"),
                                 culture=column("pool_id"), day=column("time_point"),
                                 sample=column("sample_id")))
        rows = rows.loc[column("treatment") == "NONE"].copy()
        rows["day"] = rows.day.map({"D11": 11, "D30": 30, "D52": 52}).astype(int)
    meta = pd.read_csv(cuomo, sep="\t", usecols=["cell_name", "donor_long_id", "experiment",
                                                "day", "plate_id", "well_type", "donor"])
    assert meta.well_type.eq("single cell").all()
    meta = meta.rename(columns=dict(cell_name="cell", donor_long_id="line", experiment="culture", plate_id="sample"))
    meta["day"] = meta.day.str.removeprefix("day").astype(int)
    for frame in (rows, meta):
        assert frame.cell.is_unique
        frame["donor_id"] = frame.line.map(lambda value: re.fullmatch(r"HPSI\d+[a-z]?-([a-z0-9]+)_\d+", value, re.I).group(1).lower())
        frame["sample"] = frame["sample"].astype(str)
    assert (meta.donor.str.lower() == meta.donor_id).all()
    return {"Jerber": rows, "Cuomo": meta}


def eligible(meta):
    tracks = {}
    for study, frame in meta.items():
        for (culture, line, donor), group in frame.groupby(["culture", "line", "donor_id"], sort=True):
            days = {int(day): np.sort(values.index.to_numpy()) for day, values in group.groupby("day") if len(values) >= 10}
            required = [[11, 30, 52]] if study == "Jerber" else [[0, 1, 2, 3], [0, 1, 2], [1, 2, 3]]
            schedule = next((days_needed for days_needed in required if set(days_needed) <= days.keys()), [])
            if schedule:
                key = (study, culture, line, donor)
                tracks[key] = {day: days[day] for day in schedule}
    return tracks


def assign(tracks, tier):
    # Assign whole cultures before considering donor overlap. Never inspect an expression outcome.
    split_for = {}
    for study in sorted(set(k[0] for k in tracks)):
        cultures = sorted({k[1] for k in tracks if k[0] == study}, key=lambda c: rank(f"{tier}/{study}/{c}"))
        n = max(1, round(.15 * len(cultures)))
        if len(cultures) <= 2*n:
            raise ValueError(f"insufficient independent cultures in {study}")
        for i, culture in enumerate(cultures):
            split_for[study, culture] = "test" if i < n else ("val" if i < 2*n else "train")
    selected, used, rejected = {}, set(), []
    for role in ("test", "val", "train"):
        pool = [k for k in tracks if split_for[k[:2]] == role]
        kept = [k for k in pool if k[3] not in used]
        rejected += [list(k) + [role] for k in pool if k[3] in used]
        if tier == "pilot":
            cap = 12 if role == "train" else 4
            kept = [k for s in sorted(set(k[0] for k in kept))
                    for k in sorted((k for k in kept if k[0] == s), key=lambda k: rank("/".join(k)))[:cap]]
        selected.update((k, role) for k in kept)
        used.update(k[3] for k in kept)
    for s in {k[0] for k in tracks}:
        if {v for k, v in selected.items() if k[0] == s} != {"train","val","test"}:
            raise ValueError(f"{tier} split lost a role in {s}")
    return selected, rejected


def sample_cells(tracks, selected):
    populations = {}
    for key in sorted(selected):
        for day, rows in tracks[key].items():
            population = (*key, day)
            seed = int(rank("/".join(map(str, population)))[:16], 16)
            populations[population] = np.random.default_rng(seed).choice(rows, min(64, len(rows)), replace=False)
    return populations


def jerber_values(path, index, symbols):
    with h5py.File(path) as f:
        names = f["var"][:]["index"].astype(str)
        unique, count = np.unique(names, return_counts=True)
        good = set(unique[count == 1])
        source = {name: i for i, name in enumerate(names) if name in good}
        target = [i for i, name in enumerate(symbols) if name in source]
        cols = [source[symbols[i]] for i in target]
        measured = np.zeros(len(symbols), bool)
        measured[target] = True
        x = np.zeros((len(index), len(symbols)), np.float32)
        ptr = f["X/indptr"][:]
        for start in range(0, len(ptr) - 1, 1024):
            stop = min(start + 1024, len(ptr) - 1)
            left, right = np.searchsorted(index, [start, stop])
            if left == right:
                continue
            a, b = ptr[[start, stop]]
            block = csr_matrix((f["X/data"][a:b], f["X/indices"][a:b], ptr[start:stop+1]-a),
                               shape=(stop-start, len(names)))[index[left:right]-start]
            total = np.asarray(block.sum(axis=1), dtype=np.float64).ravel()
            assert (total > 0).all() and (block.data >= 0).all()
            x[left:right, target] = np.log1p(block[:, cols].toarray() * (10000. / total[:, None]))
    return x, measured


def cuomo_values(path, index, meta, gene_ids):
    cells = meta.loc[index, "cell"].to_numpy()
    features = {name: i for i, name in enumerate(gene_ids)}
    x = np.zeros((len(index), len(gene_ids)), np.float32)
    total = np.zeros(len(index), np.float64)
    measured = np.zeros(len(gene_ids), bool)
    seen = set()
    with ZipFile(path) as archive, archive.open("raw_counts.csv") as stream:
        header = next(csv.reader([stream.readline().decode()]))[1:]
        positions = {cell: i for i, cell in enumerate(header)}
        assert len(positions) == len(header) and set(header) == set(meta.cell)
        columns = [positions[cell] for cell in cells]
        for line in stream:
            label, data = line.rstrip().split(b",", 1)
            feature = label.strip(b'"').decode().split("_", 1)[0]
            if not feature.startswith("ENSG"):
                continue
            if feature in seen:
                raise ValueError("duplicate Cuomo feature " + feature)
            seen.add(feature)
            row = np.fromstring(data, sep=",", dtype=np.float64)
            assert len(row) == len(header)
            values = row[columns]
            assert np.isfinite(values).all() and (values >= 0).all()
            total += values
            if feature in features:
                x[:, features[feature]] = values
                measured[features[feature]] = True
    assert (total > 0).all()
    # The author file contains prefiltered endogenous genes; its full available
    # endogenous count sum is the denominator before projection onto our panel.
    x = np.log1p(x * (10000. / total[:, None])).astype(np.float32)
    return x, measured


def write_tier(out, tier, selected, rejected, populations, meta, values, rows, masks, genes):
    out.mkdir(parents=True, exist_ok=True)
    cap = 64 if tier == "large" else 8
    edges = []
    for key in sorted(selected):
        days = sorted(p[-1] for p in populations if p[:-1] == key)
        edges.extend((key,a,b,step) for step,(a,b) in enumerate(zip(days,days[1:])))
    n = len(edges)
    archive = dict(feature_names=np.array(genes), expression_unit=np.array("log1p_normalized"),
                   observation_unit=np.array("cell"), species=np.array("human"),
                   normalization_target_sum=np.array(10000.), protocol=np.array("group"),
                   source_kind=np.array("pretreatment"), endpoint_label=np.array("natural differentiation"),
                   action_version=np.array("natural-v1"), dose_unit=np.array("abstract"),
                   active=np.zeros(n, bool), intensity=np.zeros(n, "f4"), event=np.zeros(n, "i8"),
                   condition_id=np.full(n, "natural"), family_id=np.full(n, "natural"),
                   donor_identity_source=np.array("HipSci participant code extracted from the author HPSI line ID"))
    lists = defaultdict(list)
    mapfile = out / "cell_manifest.tsv.gz"
    with gzip.open(mapfile, "wt", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["population_id","split","study","culture","line","canonical_donor","day","position","cell_id","library_or_plate"])
        for pop, ix in sorted(populations.items()):
            key, day = pop[:-1], pop[-1]
            if key not in selected:
                continue
            study, culture, line, donor = key
            for j, i in enumerate(ix[:cap]):
                obs = meta[study].loc[i]
                writer.writerow(["/".join([study,culture,line,f"D{day}"]), selected[key], study, culture, line,
                                 donor, day, j, obs.cell, obs["sample"]])
    clouds = {}
    for end in ("source", "target"):
        clouds[end] = np.zeros((n,cap,len(genes)),np.float32)
        archive[end+"_valid"] = np.zeros((n,cap),bool)
        archive[end+"_observed"] = np.zeros((n,len(genes)),bool)
    for i,(key,a,b,step) in enumerate(edges):
        study,culture,line,donor = key
        trajectory = "/".join([study,culture,line])
        lists["trajectory_id"].append(trajectory)
        lists["step_index"].append(step)
        lists["elapsed_hours"].append(float(24*(b-a)))
        lists["source_time_hours"].append(float(24*a))
        lists["group_id"].append(study+"/"+culture)
        lists["background_id"].append(study)
        lists["split"].append(selected[key])
        for end,day in (("source",a),("target",b)):
            ix = populations[(*key,day)][:cap]
            j = np.searchsorted(rows[study],ix)
            assert (rows[study][j] == ix).all()
            count = len(ix)
            clouds[end][i,:count] = values[study][j]
            archive[end+"_valid"][i,:count] = True
            archive[end+"_observed"][i] = masks[study]
            lists[end+"_id"].append(f"{trajectory}/D{day}")
            lists[end+"_sample_id"].append(culture+"/"+"+".join(sorted(set(meta[study].loc[ix,"sample"]))))
            lists[end+"_dataset_id"].append(study)
            lists[end+"_donor_id"].append(line)
            lists[end+"_canonical_donor_id"].append("HipSci:"+donor)
    for key,val in lists.items():
        archive[key] = np.array(val)
    for end in clouds:
        archive[end+"_x"] = clouds[end]
    target = out / "edges.npz"
    with (out/"edges.npz.part").open("wb") as f:
        np.savez_compressed(f, **archive)
    (out/"edges.npz.part").replace(target)
    from src.world.data import Archive, GeneStats
    parsed = Archive(target, "endpoint")
    by_role = {}
    for role in ("train","val","test"):
        by_role[role] = {}
        for study in sorted(meta):
            subset = [k for k,v in selected.items() if v==role and k[0]==study]
            by_role[role][study] = dict(histories=len(subset), donors=len({k[3] for k in subset}),
                                       cultures=len({k[1] for k in subset}),
                                       edges=int(np.sum((parsed.splits==role)&(parsed.data["source_dataset_id"]==study))))
    for path in parsed.trajectories:
        for before,after in zip(path,path[1:]):
            np.testing.assert_array_equal(parsed.data["target_x"][before],parsed.data["source_x"][after])
    # Audit the same original physical samples and canonical donors across both studies.
    table = pd.read_csv(mapfile,sep="\t",dtype=str)
    for fields in [["canonical_donor"],["study","culture"],["study","library_or_plate"],["study","cell_id"]]:
        assert table.groupby(fields).split.nunique().max()==1, fields
    assert not table.duplicated(["study","cell_id"]).any()
    idx = parsed.indices("train")[:2]
    stats = GeneStats.fit(parsed)
    parsed.batch(idx,stats,"cpu")
    receipt = dict(tier=tier, native_reader="src.world.data.Archive(endpoint); Archive.batch CPU",
                   genes=len(genes), observed_genes={s:int(m.sum()) for s,m in masks.items()},
                   unique_observed_cells=len(table), tier_cells_per_population_cap=cap, edges=n,
                   times=sorted(set(archive["elapsed_hours"])), by_role=by_role,
                   excluded_cross_split_histories=len(rejected), dropped_histories=rejected,
                   native_provenance=parsed.provenance_audit,
                   files={p.name:dict(bytes=p.stat().st_size,sha256=digest(p)) for p in (target,mapfile)})
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--code",type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.code.resolve()))
    data, root = args.data, args.root
    jerber = data/"Jerber 2021/all_timepoints_subsampled.h5"
    cuomo = data/"Cuomo 2020/raw_counts.csv.zip"
    info = data/"Cuomo 2020/cell_metadata_cols.tsv"
    files = {jerber:"1a706f0abe29359bbf12614409f839231003e19870a98c944580c1ba355ad906",
             cuomo:"f85c2e6b768e3096bd3a9150545ce92e9acf5050e2a8df9f3df52cea18e7f90b",
             info:"35c6c5bc9306fe5982040c1bf9397a45fce8cc8a513f03bb3291dd282b63d294"}
    for path,expected in files.items():
        if digest(path)!=expected:
            raise ValueError(f"input identity mismatch: {path}")
    meta=read_metadata(jerber,info)
    tracks=eligible(meta)
    formal,drops=assign(tracks,"large")
    pilot, pilot_drops=assign({k:v for k,v in tracks.items() if formal.get(k)=="train"},"pilot")
    populations=sample_cells(tracks,formal)
    panel=root/"catalog/genes.tsv"
    axes=pd.read_csv(panel,sep="\t",dtype=str)
    genes=axes.gene_id.tolist()
    symbols=axes.gene_symbol.tolist()
    assert len(set(genes))==len(genes) and len(set(symbols))==len(symbols)
    rows={s:np.unique(np.concatenate([ix for k,ix in populations.items() if k[0]==s])) for s in meta}
    print("metadata selected",len(formal),len(pilot),{s:len(r) for s,r in rows.items()},flush=True)
    xv,xm=jerber_values(jerber,rows["Jerber"],symbols)
    yv,ym=cuomo_values(cuomo,rows["Cuomo"],meta["Cuomo"],genes)
    print("expression mapped",xm.sum(),ym.sum(),flush=True)
    for tier,chosen,omitted in (("pilot",pilot,pilot_drops),("large",formal,drops)):
        receipt=write_tier(root/tier/"temporal",tier,chosen,omitted,populations,meta,
                           {"Jerber":xv,"Cuomo":yv},rows,{"Jerber":xm,"Cuomo":ym},genes)
        print(tier, receipt["by_role"], flush=True)
    provenance=dict(panel_sha256=digest(panel),sources={str(p):dict(sha256=h,bytes=p.stat().st_size) for p,h in files.items()},
                    authors={"Jerber":"https://doi.org/10.1038/s41588-021-00801-6","Cuomo":"https://zenodo.org/records/3625024"},
                    total_eligible_histories=len(tracks),pilot_uses_formal_training_only=True,
                    native_reader_sha256=digest(args.code/"src/world/data.py"))
    (root/"catalog/temporal_sources.json").write_text(json.dumps(provenance,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
