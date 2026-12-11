"""Join published cardiac differentiation records and hold out whole donor batches."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from gse114412_external import evaluate


def read_table(root, asset):
    with gzip.open(root / f'GSE175634_{asset}.gz', 'rt') as stream:
        return list(csv.DictReader(stream, delimiter='\t'))


def prepare(root, axis_path):
    collection = read_table(root, 'collection_metadata.txt')
    design = read_table(root, 'experimental_design.txt')
    cell_rows = read_table(root, 'cell_metadata.tsv')
    cell_indices = read_table(root, 'cell_indices.tsv')
    genes = read_table(root, 'gene_indices_counts.tsv')

    collection_keys = {(row['Line'], int(row['Differentiation Day']), int(row['Experiment Batch']),
                        int(row['col'])): int(row['Diff Start  Batch']) for row in collection}
    pool_keys = {(row['Line'], int(row['Day'].split()[-1]), f"E{row['Exp']}CD{row['CD']}col{row['col']}"):
                 (int(row['Exp']), int(row['col'])) for row in design}
    assert len(collection_keys) == len(collection) == len(pool_keys) == len(design)
    assert set(collection_keys) == {(donor, day, *key) for (donor, day, _), key in pool_keys.items()}
    cell_index = {row['cell_name']: int(row['cell_index']) - 1 for row in cell_indices}
    assert len(cell_index) == len(cell_indices) == len(cell_rows)
    assert set(cell_index.values()) == set(range(len(cell_rows)))
    assert set(cell_index) == {row['cell'] for row in cell_rows}
    populations = defaultdict(list)
    donor_batch = {}
    support = set()
    for row in cell_rows:
        donor = 'NA' + row['individual']
        day = int(row['diffday'].removeprefix('day'))
        pool_key = donor, day, row['exp.grp']
        batch, collection_id = pool_keys[pool_key]
        start = collection_keys[donor, day, batch, collection_id]
        assert donor_batch.setdefault(donor, batch) == batch
        support.add(pool_key)
        populations[(donor, start, day)].append(cell_index[row['cell']])

    schedules = [(1, (7, 11, 15)), (2, (3, 7, 11))]
    rng = np.random.default_rng(20261208)
    selected = {}
    batch_of, schedule_of = {}, {}
    cell_counts = []
    for donor, batch in sorted(donor_batch.items()):
        for schedule_index, (start, days) in enumerate(schedules):
            counts = [len(populations[donor, start, day]) for day in days]
            unit = f'{donor}/start{start}'
            cell_counts.append(dict(unit=unit, batch=batch, days=days, cells=counts))
            if min(counts) < 64:
                continue
            batch_of[unit], schedule_of[unit] = batch, schedule_index
            for visit, day in enumerate(days):
                selected[unit, visit] = rng.choice(sorted(populations[donor, start, day]), 64, replace=False)
    chosen = np.concatenate(list(selected.values()))
    assert len(chosen) == len(np.unique(chosen))
    assert all(set(schedule_of[unit] for unit, batch in batch_of.items() if batch == fold) == {0, 1}
               for fold in donor_batch.values())

    with axis_path.open() as stream:
        axis = [row['symbol'] for row in csv.DictReader(stream, delimiter='\t')]
    gene_names = [row['gene_name'] for row in genes]
    gene_counts, axis_counts = Counter(gene_names), Counter(axis)
    axis_index = {name: i for i, name in enumerate(axis)}
    gene_slots = np.array([axis_index[name] if name and gene_counts[name] == axis_counts[name] == 1 else -1
                           for name in gene_names])
    assert [int(row['gene_index']) for row in genes] == list(range(1, len(genes) + 1))
    mask = np.zeros(len(axis), dtype=bool)
    mask[gene_slots[gene_slots >= 0]] = True
    lookup = np.full(len(cell_index), -1, dtype=int)
    lookup[chosen] = np.arange(len(chosen))
    total = np.zeros(len(chosen), dtype=np.int64)
    counts = np.zeros((len(chosen), len(axis)), dtype=np.int32)
    with gzip.open(root / 'GSE175634_cell_counts.mtx.gz', 'rt') as stream:
        assert stream.readline().split() == ['%%MatrixMarket', 'matrix', 'coordinate', 'integer', 'general']
        n_genes, n_cells, n_entries = map(int, stream.readline().split())
        assert (n_genes, n_cells) == (len(genes), len(cell_index))
        read_entries = 0
        for frame in pd.read_csv(stream, sep=r'\s+', header=None, dtype=np.int32, chunksize=1_000_000):
            entries = frame.to_numpy()
            read_entries += len(entries)
            selected_cells = lookup[entries[:, 1] - 1]
            keep = selected_cells >= 0
            cells = selected_cells[keep]
            values = entries[keep, 2]
            slots = gene_slots[entries[keep, 0] - 1]
            np.add.at(total, cells, values)
            available = slots >= 0
            np.add.at(counts, (cells[available], slots[available]), values[available])
    assert read_entries == n_entries and np.all(total > 0)
    normalized = np.log1p(counts.astype(np.float32) * (10000 / total[:, None])).astype(np.float32)
    bags = {key: normalized[i * 64:(i + 1) * 64] for i, key in enumerate(selected)}
    audit = dict(collection_rows=len(collection), design_rows=len(design), joined_pools=len(support),
                 matrix_cells=n_cells, matrix_genes=n_genes, matrix_entries=read_entries, donors=len(donor_batch),
                 donor_counts_by_batch=dict(Counter(donor_batch.values())), windows=len(batch_of),
                 scored_donors=len({unit.split('/')[0] for unit in batch_of}), measured_genes=int(mask.sum()),
                 selected_cells=len(chosen), cells_by_unit=cell_counts,
                 bag_index_sha256=hashlib.sha256(chosen.astype('<i8').tobytes()).hexdigest())
    return (bags, mask, batch_of, schedule_of), audit


if __name__ == '__main__':
    root, checkpoint, axis, probe_dir, output = map(Path, sys.argv[1:6])
    crossfit_reader = '--crossfit-reader' in sys.argv[6:]
    design, audit = prepare(root, axis)
    output.mkdir(exist_ok=False)
    (output / 'admission.json').write_text(json.dumps(audit, indent=2) + '\n')
    for reset in ((False,) if crossfit_reader else (False, True)):
        result = evaluate(root, None, checkpoint, axis, probe_dir, reset=reset,
                          external_design=design, crossfit_reader=crossfit_reader)
        (output / f"{result['encoder']}.json").write_text(json.dumps(result, indent=2) + '\n')
