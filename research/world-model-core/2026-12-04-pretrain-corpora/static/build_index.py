"""Build small, traceable population-to-H5AD row indices; no expression duplication."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import numpy as np

from genes import FORMAL_HELD, PILOT_HELD, strings


BAG = 32
TABULA_ID = "53d208b0-2cfd-4366-9866-c3c6114081bc"


def csr_layout(f):
    key = "raw/X" if "raw/X" in f else "X"
    matrix = f[key]
    if matrix.attrs.get("encoding-type") != "csr_matrix":
        raise ValueError(f"{key} is not CSR")
    var = f["raw/var" if key == "raw/X" else "var"]
    ids = strings(var, var.attrs["_index"])
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate feature identifiers in source")
    human = np.char.startswith(ids, "ENSG")
    if "feature_reference" in var:
        human &= strings(var, "feature_reference") == "NCBITaxon:9606"
    if "feature_biotype" in var:
        human &= strings(var, "feature_biotype") == "gene"
    # On a raw layer the post-normalization var/feature_is_filtered flag has no bearing.
    if "feature_is_filtered" in var:
        human &= ~var["feature_is_filtered"][:].astype(bool)
    return key, ids, human


def index_asset(spec, panel, suite, output):
    path = Path(spec["path"])
    with h5py.File(path) as f:
        key, genes, human = csr_layout(f)
        assayed = {g: j for j, g in enumerate(genes) if human[j]}
        columns = np.array([assayed.get(g, -1) for g in panel], dtype="int32")
        if np.count_nonzero(columns >= 0) < len(panel)//2:
            raise ValueError(f"{path}: insufficient measured human RNA coverage")
        obs = f["obs"]
        donors = strings(obs, "donor_id")
        assays = strings(obs, "assay")
        tissues = strings(obs, "tissue")
        sample_col = spec.get("sample_column") or ("sample_id" if "sample_id" in obs else "")
        samples = strings(obs, sample_col) if sample_col else np.full(len(donors), "")
        keep = obs["is_primary_data"][:].astype(bool)
        keep &= ~np.isin(np.char.lower(donors), ["", "na", "nan", "unknown", "pooled", "not applicable"])
        # Quantitative UMI RNA; restrict Tabula to 10x; retain native 10x, Drop-seq,
        # and other explicitly listed published whole-transcriptome UMI assays per asset.
        assay_names = spec["assays"]
        keep &= np.isin(assays, assay_names)
        if sample_col:
            # Missing sample ID is recorded as unavailable, with donor/tissue/assay retained.
            samples = np.where(np.isin(np.char.lower(samples), ["unknown", "nan", "na"]), "", samples)
        ptr = f[key]["indptr"][:]
        keep &= np.diff(ptr) > 0
        role = np.full(len(donors), spec["split"], dtype="U5")
        if suite == "pilot":
            if spec["dataset_id"] != TABULA_ID:
                raise ValueError("pilot is a subset of formal Tabula training")
            keep &= ~np.isin(donors, list(FORMAL_HELD))
            for donor, split in PILOT_HELD.items():
                role[donors == donor] = split
        indices = np.flatnonzero(keep)
        if not len(indices):
            raise ValueError(f"{path}: no qualified cells")
        # Groups cannot cross donors, assays, tissues or source samples. Integer grouping
        # avoids a multi-million-row string table. Identities can be reconstructed from source rows.
        keys = [np.unique(arr, return_inverse=True)[1] for arr in (donors, samples, tissues, assays)]
        order = indices[np.lexsort(tuple(arr[indices] for arr in reversed(keys)))]
        differences = np.zeros(len(order)-1, dtype=bool)
        for arr in keys:
            differences |= np.diff(arr[order]) != 0
        bounds = np.r_[0, 1+np.flatnonzero(differences), len(order)]
        rng = np.random.default_rng(14993)
        groups, rows, first = [], [], []
        for i, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
            selected = order[lo:hi]
            if suite == "pilot" and len(selected) > 256:
                selected = np.sort(rng.choice(selected, 256, replace=False))
            groups.append(len(selected))
            size = (len(selected)+BAG-1)//BAG
            a = np.full(size*BAG, -1, dtype="int32")
            a[:len(selected)] = selected
            rows.append(a.reshape(size, BAG))
            first.append(np.full(size, selected[0], dtype="int32"))
        cell_rows = np.concatenate(rows)
        first = np.concatenate(first)
        # Store source-row provenance and per-bag metadata; dataset path remains in the catalogue.
        np.savez_compressed(output, cell_rows=cell_rows, split=role[first], donor=donors[first],
                            sample=samples[first], tissue=tissues[first], assay=assays[first],
                            columns=columns, rna_columns=np.flatnonzero(human).astype("int32"))
        selected_role = role[cell_rows[cell_rows >= 0]]
        unique = np.unique(donors[first])
        return dict(dataset_id=spec["dataset_id"], path=str(path.resolve()), bytes=path.stat().st_size,
                    source_rows=len(donors), source_genes=len(genes), layer=key,
                    annotation_group="raw/var" if key == "raw/X" else "var",
                    full_human_rna_columns=int(human.sum()), panel_measured=int((columns>=0).sum()),
                    sample_id_column=sample_col, eligible_before_subsample=len(indices),
                    cells=sum(groups), donors=len(unique), bags=len(cell_rows), groups=len(groups),
                    assay_counts={a: int(np.count_nonzero(assays[cell_rows[cell_rows>=0]]==a)) for a in sorted(set(assays[first]))},
                    split_cells={s: int(np.sum(selected_role==s)) for s in ("train", "val", "test")},
                    donor_names=unique.tolist(), input_size_bytes=path.stat().st_size)


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("spec", type=Path)
    parser.add_argument("genes", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--suite", required=True, choices=("pilot", "large"))
    parser.add_argument("--available", action="store_true",
                        help="Build per-study indices as source downloads finish. Publish the combined index only when all sources exist.")
    args = parser.parse_args()
    rows = [line.split("\t") for line in args.genes.read_text(encoding="utf-8").splitlines()]
    if rows[0] != ["gene_id","gene_symbol"]:
        raise ValueError("invalid panel")
    panel = np.array([row[0] for row in rows[1:]], dtype=str)
    specs = json.loads(args.spec.read_text(encoding="utf-8"))
    if len(set(s["dataset_id"] for s in specs)) != len(specs):
        raise ValueError("duplicate source")
    if len(set(str(Path(s["path"]).resolve()) for s in specs)) != len(specs):
        raise ValueError("duplicate H5AD path")
    study_roles = {}
    for s in specs:
        if args.available and not Path(s["path"]).is_file():
            continue
        if s["split"] not in ("train", "val", "test") or study_roles.setdefault(s["collection_id"], s["split"]) != s["split"]:
            raise ValueError("invalid or crossing collection split")
    if not args.output.is_dir():
        args.output.mkdir(parents=True)
    if (args.output/"index.json").exists():
        raise FileExistsError(args.output/"index.json")
    manifest = dict(suite=args.suite, bag_cells=BAG, genes_sha256=fingerprint(args.genes),
                    feature_names=panel.tolist(), assets=[])
    for s in specs:
        if args.available and not Path(s["path"]).is_file():
            continue
        idx = args.output/(s["dataset_id"]+".npz")
        cached = idx.with_suffix(".json")
        key = hashlib.sha256((json.dumps(s, sort_keys=True)+manifest["genes_sha256"]+args.suite+
                              fingerprint(Path(__file__))+str(Path(s["path"]).stat().st_size)).encode()).hexdigest()
        if idx.is_file() and cached.is_file() and json.loads(cached.read_text()).get("cache_key") == key:
            entry = json.loads(cached.read_text())
            if entry["index_sha256"] != fingerprint(idx):
                raise ValueError(f"damaged index: {idx}")
        else:
            tmp = idx.with_suffix(".part.npz")
            entry = index_asset(s, panel, args.suite, tmp)
            tmp.replace(idx)
            entry.update(cache_key=key, index=idx.name, index_sha256=fingerprint(idx),
                         collection_id=s["collection_id"], declared_split=s["split"])
            cached.write_text(json.dumps(entry, indent=2)+"\n", encoding="utf-8")
        manifest["assets"].append(entry)
        print(s["dataset_id"], entry["cells"], entry["bags"], entry["split_cells"], flush=True)
    if len(manifest["assets"]) != len(specs):
        return
    totals = {r: sum(a["split_cells"][r] for a in manifest["assets"]) for r in ("train","val","test")}
    if not all(totals.values()):
        raise ValueError(f"missing split: {totals}")
    manifest["split_cells"] = totals
    shutil.copyfile(args.genes, args.output/"genes.tsv")
    tmp = args.output/"index.part"
    tmp.write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
    tmp.replace(args.output/"index.json")


if __name__ == "__main__":
    main()
