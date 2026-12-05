"""Run the existing pretrainer against a study index without expanding all H5ADs to NPY."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import h5py
import numpy as np
from scipy.sparse import csr_matrix


def project(asset, matrix, rows, ptr, cols, rna):
    """Read proximate original rows together, preserving requested order."""
    rows = np.asarray(rows)
    result = np.zeros((len(rows), len(cols)), dtype="f4")
    measured = cols >= 0
    for chunk in np.unique(rows // 32):
        take = np.flatnonzero(rows // 32 == chunk)
        start, end = int(rows[take].min()), int(rows[take].max()) + 1
        a, b = ptr[[start, end]]
        sub = csr_matrix((matrix["data"][a:b], matrix["indices"][a:b], ptr[start:end+1]-a),
                         shape=(end-start, asset["source_genes"]))[rows[take]-start]
        if not np.isfinite(sub.data).all() or (sub.data < 0).any() or (np.floor(sub.data) != sub.data).any():
            raise ValueError(f"non-count source values: {asset['dataset_id']}")
        denom = np.asarray(sub[:, rna].sum(axis=1, dtype=np.float64)).ravel()
        if (denom <= 0).any():
            raise ValueError("empty measured library")
        result[np.ix_(take, measured)] = np.log1p(sub[:, cols[measured]].toarray() * (10000 / denom[:, None]))
    return result


def open_archive(folder):
    from src.world.data import Archive, disjoint
    from src.world.provenance import audit_archive_provenance
    folder = Path(folder)
    manifest = json.loads((folder / "index.json").read_text())
    obj = Archive.__new__(Archive)
    obj.kind, obj.path = "static", folder
    obj.features = np.array(manifest["feature_names"])
    obj.genes, obj.cells = len(obj.features), manifest["bag_cells"]
    obj.normalization_target_sum = 10000.
    obj.species, obj.observation_unit, obj.expression_unit = "human", "cell", "log1p_normalized"
    obj.context_dim = obj.paired_dim = obj.group_aux_dim = 0
    obj.gene_groups = None
    arrays = {k: [] for k in ("split", "group_id", "source_id", "source_valid", "source_donor_id",
                               "source_dataset_id", "source_sample_id")}
    assets, offsets = [], [0]
    for a in manifest["assets"]:
        idx = folder / a["index"]
        if hashlib.sha256(idx.read_bytes()).hexdigest() != a["index_sha256"]:
            raise ValueError(f"index checksum mismatch: {idx}")
        with np.load(idx) as zz:
            ids, columns, rna = zz["cell_rows"], zz["columns"], zz["rna_columns"]
            n = len(ids)
            if np.unique(ids[ids >= 0]).size != (ids >= 0).sum():
                raise ValueError("reused original cell within a study")
            h = h5py.File(a["path"], "r", rdcc_nbytes=4*1024**2)
            assets.append((a, h, ids, columns, rna, h[a["layer"]]["indptr"][:]))
            offsets.append(offsets[-1]+n)
            uid, donor = a["dataset_id"], zz["donor"]
            groups = np.char.add(uid + "/", donor)
            samples = np.array([f"{d}/{s}" if s else d for d,s in zip(donor, zz["sample"])])
            per_asset = dict(split=zz["split"], group_id=groups, source_valid=ids>=0,
                             source_id=np.array([f"{uid}/bag/{i}" for i in range(n)]),
                             source_donor_id=donor, source_dataset_id=np.full(n, uid),
                             source_sample_id=samples)
            for k,v in per_asset.items():
                arrays[k].append(v)
    obj.data = {k:np.concatenate(v) for k,v in arrays.items()}
    obj.splits, obj.groups, obj.sources = [obj.data[k] for k in ("split", "group_id", "source_id")]
    obj.n = len(obj.splits)
    offsets = np.asarray(offsets)
    if set(obj.splits) != {"train","val","test"}:
        raise ValueError("missing split")
    disjoint(obj.groups, obj.splits, "donor")
    disjoint(obj.sources, obj.splits, "population")
    obj.provenance_audit = audit_archive_provenance(obj.data)

    class IndexedField:
        def __init__(self, expression):
            self.expression = expression
            self.ndim = 3 if expression else 2
            self.shape = (obj.n, obj.cells, obj.genes) if expression else (obj.n, obj.genes)

        def __getitem__(self, selection):
            scalar = isinstance(selection, (int,np.integer))
            bags = np.atleast_1d(selection)
            origin = np.searchsorted(offsets[1:], bags, side="right")
            dims = (len(bags), obj.cells, obj.genes) if self.expression else (len(bags),obj.genes)
            out = np.zeros(dims, dtype="f4" if self.expression else bool)
            for j in np.unique(origin):
                a,h,ids,cols,rna,ptr=assets[j]
                where = np.flatnonzero(origin==j)
                if self.expression:
                    raw = ids[bags[where]-offsets[j]]
                    bag, slot = np.where(raw>=0)
                    out[where[bag],slot] = project(a,h[a["layer"]],raw[bag,slot],ptr,cols,rna)
                else:
                    out[where] = cols >= 0
            return out[0] if scalar else out
    obj.data.update(source_x=IndexedField(True), source_observed=IndexedField(False))
    return obj


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("index", type=Path)
    ap.add_argument("--code", required=True)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    args=ap.parse_args()
    sys.path.insert(0,args.code)
    from src.world import training
    from src.world.data import GeneStats
    archive=open_archive(args.index)
    if args.output:
        from count_stats import moments
        sums = np.zeros(archive.genes)
        squares = sums.copy()
        count = np.zeros(archive.genes, dtype="int64")
        for entry in json.loads((args.index/"index.json").read_text())["assets"]:
            moments(args.index,entry)
            with np.load(args.index/(entry["dataset_id"]+".moments.npz")) as stored:
                sums += stored["sums"]
                squares += stored["squares"]
                count += stored["counts"]
        mean=sums/np.maximum(count,1)
        std=np.sqrt(np.maximum(squares/np.maximum(count,1)-mean**2,0))
        std[std<1e-5]=1.
        stats = GeneStats(mean,std,count)
        # Reuse the unmodified optimizer, objective and checkpoint path; only data access
        # and the sequential calculation of the same train-only moments differ.
        with patch.object(training, "Archive", return_value=archive), patch.object(GeneStats,"fit",return_value=stats):
            training.pretrain(args.index/"index.json", args.output,
                              training.TrainConfig(steps=args.steps,device=args.device))
    else:
        identity = GeneStats(np.zeros(archive.genes),np.ones(archive.genes),np.ones(archive.genes))
        for role in ("train","val","test"):
            ix = archive.indices(role)
            v = archive.batch(ix[:2], identity, "cpu", cap=8)["source"]
            print(role, len(ix), tuple(v["x"].shape), flush=True)


if __name__ == "__main__":
    main()
