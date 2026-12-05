"""Freeze the passive Tabula Pilot-A cohort on the preceding study's donor split."""
import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def category(obs, key):
    field = obs[key]
    return field["categories"].asstr()[:], field["codes"][:]


def prepare(raw_path, prior_manifest, out):
    start = time.monotonic()
    prior = json.loads(prior_manifest.read_text(encoding="utf-8"))
    if raw_path.stat().st_size != prior["source_bytes"]:
        raise ValueError("Tabula source size differs from the original static study")
    split_by_donor = {r["donor"]: r["split"] for r in prior["donors"]}
    if Counter(split_by_donor.values()) != {"train": 5, "val": 2, "test": 2}:
        raise ValueError("expected the original 5/2/2 donor partition")
    rng = np.random.default_rng(22071)
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(raw_path, "r", rdcc_nbytes=96 * 1024**2) as source:
        obs = source["obs"]
        donor_names, donor = category(obs, "donor_id")
        sample_names, sample = category(obs, "sample_id")
        tissues, t = category(obs, "tissue")
        assays, a = category(obs, "assay")
        eligible = (obs["is_primary_data"][:].astype(bool) & (sample >= 0) &
                    (t == list(tissues).index(prior["tissue"])) & (a == list(assays).index(prior["assay"])))
        counts = source["raw/X"]
        if counts.attrs["encoding-type"] != "csr_matrix":
            raise ValueError("raw/X must be CSR")
        pointers = counts["indptr"][:]
        genes = source["raw/var/" + source["raw/var"].attrs["_index"]].asstr()[:].astype(str)
        if len(set(genes)) != len(genes):
            raise ValueError("original feature axis has duplicates")
        pools = {d: rng.permutation(np.flatnonzero(eligible & (donor == list(donor_names).index(d))))
                 for d in sorted(split_by_donor)}
        quotas = {d: 0 for d in pools}
        while sum(quotas.values()) < 10000:
            before = sum(quotas.values())
            for name in quotas:
                if quotas[name] < len(pools[name]) and sum(quotas.values()) < 10000:
                    quotas[name] += 1
            if sum(quotas.values()) == before:
                raise ValueError("fewer than 10,000 eligible observations")
        # Read in physical row order, while a separate saved random rank determines inclusion.
        ranks = {int(i): j for name in pools for j, i in enumerate(pools[name][:quotas[name] + 48])}
        raw_rows = {name: [] for name in quotas}
        for row in sorted(ranks):
            lo, hi = pointers[row:row + 2]
            values = counts["data"][lo:hi]
            indices = counts["indices"][lo:hi]
            if (not np.isfinite(values).all() or (values < 0).any() or
                    not np.array_equal(values, np.rint(values)) or len(set(indices)) != len(indices)):
                raise ValueError("sampled raw data violate the integer CSR contract")
            total = values.sum(dtype=np.float64)
            if total > 0:
                name = str(donor_names[donor[row]])
                raw_rows[name].append((ranks[row], row, indices, np.log1p(values * (10000. / total))))
        picked = [(d, row, ids, x) for d in sorted(quotas)
                  for _, row, ids, x in sorted(raw_rows[d], key=lambda item: item[0])[:quotas[d]]]
        if len(picked) != 10000:
            raise ValueError("not enough verified positive libraries for the frozen donor quotas")
        prevalence = np.zeros(len(genes), np.int64)
        sample_owners = {}
        for d, row, ids, x in picked:
            sample_name = str(sample_names[sample[row]])
            if sample_owners.setdefault(sample_name, d) != d:
                raise ValueError("a selected physical sample crosses donor boundaries")
            if split_by_donor[d] == "train":
                prevalence[ids[x > 0]] += 1
        supported = np.flatnonzero(np.char.startswith(genes, "ENSG") & (prevalence > 0))
        selected = supported[np.lexsort((genes[supported], -prevalence[supported]))[:2000]]
        if len(selected) != 2000:
            raise ValueError("fewer than 2,000 train-supported genes")
        positions = np.full(len(genes), -1)
        positions[selected] = np.arange(len(selected))
        x = np.zeros((len(picked), len(selected)), np.float32)
        rows = []
        for i, (d, row, ids, values) in enumerate(picked):
            keep = positions[ids] >= 0
            x[i, positions[ids[keep]]] = values[keep]
            rows.append((row, d, str(sample_names[sample[row]]), split_by_donor[d]))
    row_id, donors, samples, roles = map(np.asarray, zip(*rows))
    if len(set(row_id)) != len(row_id):
        raise ValueError("duplicate physical row")
    for field in (donors, samples, row_id):
        sets = [set(field[roles == role]) for role in ("train", "val", "test")]
        if any(sets[i] & sets[j] for i in range(len(sets)) for j in range(i)):
            raise ValueError("physical identities overlap splits")
    np.savez_compressed(out / "static.npz", x=x, donor=donors, sample=samples, role=roles, row=row_id,
                        genes=genes[selected], tissue=prior["tissue"], assay=prior["assay"])
    write_json(out / "split_manifest.json", {"source": str(raw_path), "source_bytes": raw_path.stat().st_size,
               "prior_manifest_sha256": file_hash(prior_manifest), "archive_sha256": file_hash(out / "static.npz"),
               "data_seed": 22071, "assay": prior["assay"], "tissue": prior["tissue"], "raw_layer": "raw/X",
               "observation_id": "original zero-based row in the source release", "donor_role": split_by_donor,
               "donor_quota": quotas, "physical_samples": sample_owners, "split_cells": dict(Counter(roles)),
               "selected_row_indices": row_id.tolist(), "previously_exposed_test_donors": sorted(d for d in quotas if split_by_donor[d] == "test"),
               "r1_smoke_cell_overlap": len(set(row_id) & set(prior["selected_row_indices"])),
               "elapsed_seconds": time.monotonic() - start})
    write_json(out / "gene_manifest.json", {"method": "positive prevalence in selected training donor cells",
               "normalization": "log1p(10000 * raw / complete raw row sum)", "genes": genes[selected].tolist(),
               "training_nonzero_cells": prevalence[selected].tolist()})
    print(json.dumps({"cells": len(x), "genes": len(selected), "elapsed_seconds": time.monotonic() - start}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for field in ("raw", "prior", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.raw, args.prior, args.out)
