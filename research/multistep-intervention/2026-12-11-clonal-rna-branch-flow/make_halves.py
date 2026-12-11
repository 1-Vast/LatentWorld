"""Deterministically split WM989 cells and verify their raw UMI sums against the historical archive."""
import argparse
import csv
import gzip
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.io import mmwrite


def table(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def assign(members, ids, seed):
    prefix = seed.to_bytes(4, "big")
    side = np.full(len(ids), -1, dtype=np.int8)
    for rows in members:
        ranked = sorted(rows, key=lambda j: (hashlib.sha256(prefix + ids[j].encode("utf-8")).digest(), ids[j]))
        side[ranked] = np.arange(len(ranked)) % 2
    if (side < 0).any():
        raise ValueError("Unassigned cell")
    return side


def load_cells(root, n_cells, n_genes):
    ptr = np.fromfile(root/"indptr.i32", dtype="<i4")
    if len(ptr) != n_cells+1 or ptr[0] != 0 or np.any(np.diff(ptr.astype(np.int64)) < 0):
        raise ValueError("Invalid cell pointer array")
    if any((root/name).stat().st_size != 4*int(ptr[-1]) for name in ("indices.i32", "counts.i32")):
        raise ValueError("Raw sparse stream length differs from exported cell pointers")
    ix = np.memmap(root/"indices.i32", mode="r", dtype="<i4")
    x = np.memmap(root/"counts.i32", mode="r", dtype="<i4")
    if ix.min() < 0 or ix.max() >= n_genes or x.min() < 0:
        raise ValueError("Invalid gene index or UMI count in sparse streams")
    # The R dgCMatrix uses genes as rows. Its selected columns are the rows of this transpose.
    return sparse.csr_matrix((x, ix, ptr), shape=(n_cells, n_genes), copy=False)


def main(args):
    if args.splits < 1 or args.splits > 2**32:
        raise ValueError("Seed count must fit unsigned four-byte integers")
    groups = table(args.cells/"groups.tsv")
    cells = table(args.cells/"cells.tsv")
    keys = [(r["library"], r["clone"]) for r in groups]
    ids = [r["cell_id"] for r in cells]
    genes = (args.cells/"genes.txt").read_text(encoding="utf-8-sig").splitlines()
    if (not ids or len(set(ids)) != len(ids) or any(not i for i in ids)
            or len(set(keys)) != len(keys) or len(set(genes)) != len(genes)
            or genes != args.genes.read_text(encoding="utf-8-sig").splitlines()):
        raise ValueError("Cell identities, group identities, or historical gene axis mismatch")
    index = {key:j for j,key in enumerate(keys)}
    group = np.array([index[r["library"], r["clone"]] for r in cells], dtype=int)
    G = len(keys)
    observed_n = np.bincount(group, minlength=G)
    np.testing.assert_array_equal(observed_n, [int(r["n"]) for r in groups])
    members = [[] for _ in keys]
    for j,g in enumerate(group):
        members[g].append(j)
    raw = load_cells(args.cells, len(cells), len(genes))
    reference = sparse.load_npz(args.reference).tocsr()
    if reference.shape != (G, len(genes)):
        raise ValueError("Expected group x gene historical CSR counts")
    # int64 indicator forces exact integer accumulation even if a group sum exceeds int32.
    ones = np.ones(len(ids), dtype=np.int64)
    cell_row = np.arange(len(ids))
    args.out.mkdir(parents=True, exist_ok=True)
    existing = {p.name for p in args.out.glob("split_*.mtx*")}
    planned = {f"split_{s:03d}.mtx.gz" for s in range(args.splits)}
    if existing - planned:
        raise ValueError("Output contains other split matrices. Select a separate output directory.")
    shutil.copyfile(args.cells/"groups.tsv", args.out/"groups.tsv")
    shutil.copyfile(args.cells/"genes.txt", args.out/"genes.tsv")
    sides = []
    splits = []
    for seed in range(args.splits):
        stem = f"split_{seed:03d}"
        side = assign(members, ids, seed)
        sides.append(side)
        half_row = group + G*side.astype(np.int64)
        indicator = sparse.csr_matrix((ones, (half_row, cell_row)), shape=(2*G, len(ids)))
        if not np.array_equal(np.asarray(indicator.sum(0)).ravel(), ones):
            raise ValueError("Missing or duplicated cell in partition")
        half_n = np.bincount(half_row, minlength=2*G).reshape(2, G)
        np.testing.assert_array_equal(half_n[0], (observed_n+1)//2)
        np.testing.assert_array_equal(half_n[1], observed_n//2)
        half = (indicator @ raw).tocsr()
        if (half[:G] + half[G:] != reference).nnz:
            raise ValueError(f"{stem}: whole-panel UMI sums differ from historical group counts")
        matrix = args.out/(stem+".mtx.gz")
        pending = matrix.with_suffix(".incomplete")
        with gzip.open(pending, "wb", compresslevel=1) as handle:
            mmwrite(handle, half, field="integer", symmetry="general")
        pending.replace(matrix)
        with (args.out/(stem+".tsv")).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(("library", "clone", "n_A", "n_B"))
            writer.writerows((*key, half_n[0,j], half_n[1,j]) for j,key in enumerate(keys))
        splits.append(dict(seed=seed, matrix=matrix.name, half_cells=half_n.sum(1).tolist(),
                           raw_group_gene_mismatches=0,
                           membership_sha256=hashlib.sha256(side.tobytes()).hexdigest()))

    membership = args.out/"cell_halves.tsv.gz"
    with gzip.open(membership, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
        writer.writerow(["cell_id", "library", "clone"] + [f"split_{j:03d}" for j in range(len(sides))])
        for j,(cell_id,g) in enumerate(zip(ids,group)):
            writer.writerow([cell_id,*keys[g]] + ["AB"[v[j]] for v in sides])
    manifest = dict(groups=G, cells=len(cells), genes=len(genes),
                    method="Within each library/clone sort cells by SHA256(uint32 big-endian seed || UTF-8 complete cell_id); break digest ties by cell_id. Alternate A/B, starting A.",
                    sparse_format="Little-endian signed int32, zero-based pointers and gene indices, raw UMI counts.",
                    author_extraction=table(args.cells/"extraction.tsv")[0],
                    cell_metadata_sha256=file_hash(args.cells/"cells.tsv"),
                    groups_sha256=file_hash(args.cells/"groups.tsv"),
                    historical_genes_sha256=file_hash(args.genes),
                    historical_counts_sha256=file_hash(args.reference),
                    membership_table=membership.name, membership_file_sha256=file_hash(membership),
                    splits=splits)
    (args.out/"extraction.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf8")
    print(f"Verified {len(splits)} partitions, {G} groups, {len(ids)} cells, {len(genes)} genes.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cells", type=Path, required=True, help="Base R extract_cells.R output")
    ap.add_argument("--genes", type=Path, required=True, help="Historical wm989_genes.txt")
    ap.add_argument("--reference", type=Path, required=True, help="Historical wm989_counts.npz, groups x genes")
    ap.add_argument("--out", type=Path, required=True, help="HALVES directory for assay_halves.py")
    ap.add_argument("--splits", type=int, default=5, help="Seeds 0 through N-1 (default 5)")
    main(ap.parse_args())
