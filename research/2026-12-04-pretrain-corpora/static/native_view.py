"""Read a source index against its pinned H5AD and materialize a native static archive."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix


def materialize(index, output, limit=0):
    spec = json.loads((index / "index.json").read_text())
    panel = spec["feature_names"]
    sources = []
    groups = []
    samples = []
    splits = []
    source_rows = []
    count = 0
    for asset in spec["assets"]:
        with np.load(index / asset["index"]) as z:
            selection = np.arange(len(z["split"]))
            if limit:
                selection = np.concatenate([np.flatnonzero(z["split"] == role)[:limit]
                                            for role in ("train", "val", "test")])
            rowids = z["cell_rows"][selection]
            sources.extend(f'{asset["dataset_id"]}/bag/{i}' for i in selection)
            groups.extend(f'{asset["dataset_id"]}/{d}' for d in z["donor"][selection])
            samples.extend(f"{d}/{s}" if s else str(d) for d,s in
                           zip(z["donor"][selection],z["sample"][selection]))
            splits.extend(z["split"][selection])
            source_rows.append((asset, rowids, z["columns"], z["rna_columns"]))
            count += len(selection)
    assert set(splits) == {"train", "val", "test"}
    output.mkdir(exist_ok=True, parents=True)
    if (output / "source_x.npy").exists():
        raise FileExistsError(output)
    ncell = spec["bag_cells"]
    def allocate(name, shape, dtype):
        return np.lib.format.open_memmap(output / (name + ".npy"), mode="w+", dtype=dtype, shape=shape)
    x = allocate("source_x", (count, ncell, len(panel)), "f4")
    valid = allocate("source_valid", (count, ncell), bool)
    observed = allocate("source_observed", (count, len(panel)), bool)
    offset = 0
    for asset, ids, columns, rna in source_rows:
        measured = columns >= 0
        observed[offset:offset+len(ids)] = measured
        valid[offset:offset+len(ids)] = ids >= 0
        positions = np.flatnonzero(ids.ravel() >= 0)
        raw_ids = ids.ravel()[positions]
        order = np.argsort(raw_ids)
        raw_ids, positions = raw_ids[order], positions[order] + offset*ncell
        assert len(np.unique(raw_ids)) == len(raw_ids)
        with h5py.File(asset["path"]) as f:
            matrix = f[asset["layer"]]
            ptr = matrix["indptr"][:]
            width = asset["source_genes"]
            for start in np.unique(raw_ids // 512) * 512:
                stop = min(len(ptr)-1, start+512)
                l, h = np.searchsorted(raw_ids, [start, stop])
                a, b = ptr[[start, stop]]
                m = csr_matrix((matrix["data"][a:b], matrix["indices"][a:b], ptr[start:stop+1]-a),
                               shape=(stop-start, width))[raw_ids[l:h]-start]
                if not np.isfinite(m.data).all() or np.any(m.data < 0) or np.any(m.data != np.floor(m.data)):
                    raise ValueError(f"{asset['dataset_id']}: expected nonnegative raw RNA counts")
                totals = np.asarray(m[:, rna].sum(axis=1, dtype=np.float64)).ravel()
                if np.any(totals <= 0):
                    raise ValueError("zero RNA library in selected cells")
                mapped = np.zeros((len(totals), len(panel)), dtype="f4")
                mapped[:, measured] = np.log1p(m[:, columns[measured]].toarray() * (10000/totals[:, None]))
                x.reshape(-1, len(panel))[positions[l:h]] = mapped
        offset += len(ids)
    for array in (x, valid, observed):
        array.flush()
    for key, value in dict(feature_names=panel, split=splits, source_id=sources, group_id=groups,
                           source_dataset_id=[s.split("/")[0] for s in sources],
                           source_donor_id=[g.split("/",1)[1] for g in groups],
                           source_sample_id=samples, species="human", observation_unit="cell",
                           expression_unit="log1p_normalized", normalization_target_sum=10000.).items():
        np.save(output / (key + ".npy"), np.asarray(value), allow_pickle=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--max-bags-per-source-and-split", type=int, default=0)
    a = parser.parse_args()
    materialize(a.index, a.output, a.max_bags_per_source_and_split)
