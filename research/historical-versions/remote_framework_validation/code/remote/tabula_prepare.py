from hashlib import sha256
import json
from pathlib import Path
import sys

import h5py
import numpy as np


def categories(data, name):
    group = data[f'obs/{name}']
    return group['categories'].asstr()[:], group['codes'][:]


source, output = map(Path, sys.argv[1:])
output.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(71)
with h5py.File(source, 'r', rdcc_nbytes=24 * 1024 ** 2, rdcc_nslots=10007) as data:
    donors, donor = categories(data, 'donor_id')
    tissues, tissue = categories(data, 'tissue')
    assays, assay = categories(data, 'assay')
    samples, sample = categories(data, 'sample_id')
    primary = data['obs/is_primary_data'][:].astype(bool)
    eligible = primary & (donor >= 0) & (tissue >= 0) & (assay >= 0) & (sample >= 0)
    strata, counts = np.unique(np.stack((tissue[eligible], assay[eligible], donor[eligible]), axis=1), axis=0, return_counts=True)
    support = {}
    for (t, a, d), count in zip(strata, counts):
        if count >= 256:
            support.setdefault((int(t), int(a)), []).append((int(d), int(count)))
    t, a = sorted(support, key=lambda key: (-len(support[key]), -sum(count for _, count in support[key]), key))[0]
    qualified = np.array([d for d, _ in support[t, a]])
    assert len(qualified) >= 8, 'at least 8 eligible donors required'
    selected = rng.permutation(qualified)[:12]
    roles = {int(d): role for d, role in zip(selected, ['test'] * 2 + ['val'] * 2 + ['train'] * (len(selected) - 4))}
    mask = eligible & (tissue == t) & (assay == a)
    matrix = data['raw/X']
    assert matrix.attrs['encoding-type'] == 'csr_matrix'
    feature_name = data['raw/var'].attrs['_index']
    names = data[f'raw/var/{feature_name}'].asstr()[:]
    assert len(set(names)) == len(names)
    valid_genes = np.char.startswith(names.astype(str), 'ENSG')
    pointers = matrix['indptr'][:]
    sampled = [rng.permutation(np.flatnonzero(mask & (donor == d))) for d in selected]
    candidates = {int(row): rank for indices in sampled for rank, row in enumerate(indices[:288])}
    rows = sorted(candidates)
    positive_rows = {int(d): [] for d in selected}
    for row in rows:
        d = int(donor[row])
        start, stop = pointers[row:row + 2]
        values = matrix['data'][start:stop]
        indices = matrix['indices'][start:stop]
        assert np.isfinite(values).all() and (values >= 0).all() and np.array_equal(values, np.rint(values))
        assert len(np.unique(indices)) == len(indices)
        total = values.sum(dtype=np.float64)
        if total <= 0:
            continue
        s = int(sample[row])
        positive_rows[d].append((row, d, s, indices, np.log1p(values * (10000. / total))))
    picked = [record for records in positive_rows.values()
              for record in sorted(records, key=lambda record: candidates[record[0]])[:256]]
    kept = {d: 0 for d in positive_rows}
    donor_samples = {}
    prevalence = np.zeros(len(names), dtype=np.int64)
    for row, d, s, indices, values in picked:
        assert donor_samples.setdefault(s, d) == d, 'physical sample crosses donors'
        kept[d] += 1
        if roles[d] == 'train':
            prevalence[indices[values > 0]] += 1
    assert all(count == 256 for count in kept.values()), kept
    genes = np.flatnonzero(valid_genes & (prevalence > 0))
    genes = genes[np.lexsort((names[genes], -prevalence[genes]))[:512]]
    assert len(genes) == 512
    columns = np.full(len(names), -1)
    columns[genes] = np.arange(len(genes))

buckets = {}
for row, d, s, indices, values in picked:
    x = np.zeros(len(genes), dtype=np.float32)
    available = columns[indices] >= 0
    x[columns[indices[available]]] = values[available]
    buckets.setdefault((d, s), []).append(x)

clouds, validity, splits, group_ids, source_ids, sample_ids = [], [], [], [], [], []
for (d, s), cells in sorted(buckets.items()):
    for offset in range(0, len(cells), 32):
        chunk = np.stack(cells[offset:offset + 32])
        x = np.zeros((32, len(genes)), dtype=np.float32)
        x[:len(chunk)] = chunk
        clouds.append(x)
        validity.append(np.arange(32) < len(chunk))
        splits.append(roles[d])
        group_ids.append(donors[d])
        sample_ids.append(samples[s])
        source_ids.append(f'{d}:{s}:{offset}')
archive = output / 'tabula_static.npz'
np.savez_compressed(archive, source_x=np.stack(clouds), source_valid=np.stack(validity),
                    source_observed=np.ones((len(clouds), len(genes)), bool), feature_names=names[genes].astype(str),
                    group_id=np.array(group_ids), source_id=np.array(source_ids), split=np.array(splits),
                    source_sample_id=np.array(sample_ids), source_donor_id=np.array(group_ids),
                    expression_unit=np.array('log1p_normalized'), observation_unit=np.array('cell'),
                    species=np.array('Homo sapiens'), normalization_target_sum=np.array(10000.))
manifest = {'source': str(source), 'source_bytes': source.stat().st_size, 'assay': assays[a], 'tissue': tissues[t],
            'donors': [{'donor': donors[d], 'split': roles[d], 'cells': kept[d]} for d in roles],
            'physical_samples': len(donor_samples), 'seed': 71, 'genes': names[genes].tolist(),
            'selected_row_indices': [row for row, *_ in picked],
            'matrix': 'raw/X', 'gene_selection': 'train-only nonzero prevalence; Ensembl IDs',
            'archive_sha256': sha256(archive.read_bytes()).hexdigest()}
(output / 'tabula_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
