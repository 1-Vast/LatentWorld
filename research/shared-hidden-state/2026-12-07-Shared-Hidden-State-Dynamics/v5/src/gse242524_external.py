"""Run exploratory held-donor trajectories for the two public scaffold arms."""
import json
from pathlib import Path
import re
import sys

import h5py
import numpy as np
from scipy.sparse import csc_matrix

from gse114412_external import evaluate


def prepare(root, axis_path):
    import csv

    with axis_path.open() as stream:
        axis = [row['ensembl'] for row in csv.DictReader(stream, delimiter='\t')]
    rng = np.random.default_rng(20261208)
    results = {}
    audit = []
    for condition in ('Control', 'FMB'):
        populations = {}
        masks = []
        for path in sorted(root.glob(f'GSM*_{condition}_Donor*_filtered_feature_bc_matrix.h5')):
            match = re.fullmatch(
                rf'(GSM\d+)_{condition}_Donor([12])_Day(1|3|5|10)_filtered_feature_bc_matrix.h5', path.name)
            assert match
            accession, donor, day = match.group(1), int(match.group(2)), int(match.group(3))
            with h5py.File(path) as source:
                matrix = source['matrix']
                shape = tuple(map(int, matrix['shape'][:]))
                genes = matrix['features/id'].asstr()[:]
                barcodes = matrix['barcodes'].asstr()[:]
                assert len(barcodes) == len(set(barcodes)) == shape[1]
                all_counts = csc_matrix((matrix['data'][:], matrix['indices'][:],
                                         matrix['indptr'][:]), shape=shape)
                gene_index = {name: i for i, name in enumerate(genes)}
                assert len(gene_index) == shape[0]
                cells = rng.choice(np.argsort(barcodes), 64, replace=False)
                picked = all_counts[:, cells]
                mask = np.array([gene in gene_index for gene in axis])
                index = [gene_index[gene] for gene, present in zip(axis, mask) if present]
                totals = np.asarray(picked.sum(axis=0)).ravel()
                assert np.all(totals > 0)
                bag = np.zeros((64, len(axis)), dtype=np.float32)
                bag[:, mask] = np.log1p(picked[index].toarray().T * (10000 / totals[:, None]))
                populations[donor, day] = bag
                masks.append(mask)
                audit.append(dict(accession=accession, donor=donor, day=day, arm=condition,
                                  matrix_cells=shape[1], panel_genes=int(mask.sum())))
        assert set(populations) == {(donor, day) for donor in (1, 2) for day in (1, 3, 5, 10)}
        joint_mask = np.logical_and.reduce(masks)
        bags, batch_of, schedule_of = {}, {}, {}
        for donor in (1, 2):
            for schedule_index, days in enumerate(((1, 3, 5), (3, 5, 10))):
                unit = f'donor{donor}/days{days[0]}-{days[1]}-{days[2]}'
                batch_of[unit], schedule_of[unit] = donor, schedule_index
                for visit, day in enumerate(days):
                    bag = populations[donor, day].copy()
                    bag[:, ~joint_mask] = 0
                    bags[unit, visit] = bag
        results[condition] = bags, joint_mask, batch_of, schedule_of
    return results, audit


if __name__ == '__main__':
    root, checkpoint, axis, probe_dir, output = map(Path, sys.argv[1:])
    designs, audit = prepare(root, axis)
    result = dict(admission=audit, scores={})
    for condition, design in designs.items():
        result['scores'][condition] = [
            evaluate(root, None, checkpoint, axis, probe_dir, reset=reset, external_design=design)
            for reset in (False, True)]
    output.write_text(json.dumps(result, indent=2) + '\n')
