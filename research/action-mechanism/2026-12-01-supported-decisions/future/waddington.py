"""Reserved Waddington-OT temporal targets and equal-cell-budget replay."""

import argparse
import hashlib
import io
import json
import re
import tarfile

import h5py
import numpy as np
from scipy.sparse import csc_matrix

from run import HERE, RESEARCH, centered, digest, reference_rules, rbf_kernel, supervised_reader


ARCHIVE = RESEARCH.parent / 'datatset/Waddington-OT/GSE115943_RAW.tar'
PATTERN = re.compile(r'GSM\d+_D(\d+(?:\.\d+)?)_Dox_(C[12])_gene_bc_mat\.h5')
SEEDS = (7, 17, 29, 43, 71, 97, 113, 131)
TRAIN_DAYS = np.arange(0, 6.5, .5)
END = 6.


def sample(stream):
    raw = stream.read()
    sha = hashlib.sha256(raw).hexdigest()
    with h5py.File(io.BytesIO(raw)) as handle:
        counts = handle['mm10']
        gene = counts['genes'][:]
        matrix = csc_matrix((counts['data'][:], counts['indices'][:], counts['indptr'][:]),
                            shape=tuple(counts['shape'][:])).T.tocsr()
    return gene, matrix, sha


def panels():
    matrices, receipts = {}, {}
    with tarfile.open(ARCHIVE) as archive:
        members = {}
        for member in archive:
            match = PATTERN.fullmatch(member.name)
            if match is None:
                continue
            day, series = float(match[1]), match[2]
            if day <= 7 and (series == 'C1' or day >= 5.5):
                key = (series, day)
                if key in members:
                    raise ValueError('Duplicate raw sample identity')
                members[key] = member
        expected = {(a, float(t)) for a, days in [('C1', np.arange(0, 7.5, .5)),
                                                 ('C2', np.arange(5.5, 7.5, .5))]
                    for t in days}
        if set(members) != expected:
            raise ValueError('GEO member support differs from the frozen schedule')

        gene_axis, detection = None, None
        for day in TRAIN_DAYS:
            genes, matrix, _ = sample(archive.extractfile(members['C1', day]))
            if gene_axis is None:
                gene_axis = genes
                detection = np.zeros(len(genes), dtype=np.int64)
            np.testing.assert_array_equal(gene_axis, genes)
            detection += np.bincount(matrix.indices[matrix.data > 0], minlength=len(genes))
        panel = np.lexsort((gene_axis, -detection))[:256]

        for key, member in sorted(members.items()):
            genes, matrix, sha = sample(archive.extractfile(member))
            np.testing.assert_array_equal(gene_axis, genes)
            totals = np.asarray(matrix.sum(1)).ravel()
            if (totals <= 0).any() or (matrix.data < 0).any():
                raise ValueError('Invalid library counts')
            dense = matrix[:, panel].toarray().astype(np.float64)
            matrices[key] = np.log1p(dense*(10000/totals[:, None]))
            receipts[member.name] = {'file_sha256': sha, 'cells': len(totals)}
    return matrices, receipts, panel, gene_axis


def predictions(means, current, same_day, historical, horizon):
    history = np.stack([means['C1', day] for day in TRAIN_DAYS])
    step = int(horizon / .5)
    x, y = history[:-step], history[step:]
    pooled_current = (current+same_day)/2
    reference_delta, weights = reference_rules(history, TRAIN_DAYS, horizon)
    population = {
        'current_A_persistence': current,
        'pooled_current_persistence': pooled_current,
        'pooled_current_direct_krr': supervised_reader(x, y, pooled_current[None], rbf_kernel)[0],
        'pooled_current_residual_krr': pooled_current + supervised_reader(x, y-x, pooled_current[None], rbf_kernel)[0],
        'current_A_matched_history_linear': current + (current-historical)*step,
    }
    population.update({'pooled_current_'+name: pooled_current + reference_delta[name]
                       for name in ('linear', 'cosine_gated', 'saturating')})
    return population, weights


def source_controls(means, query, swapped, horizon, *, clock_only=False):
    history = np.stack([means['C1', day] for day in TRAIN_DAYS])
    step = int(horizon/.5)
    x, y = history[:-step], history[step:]
    train, scaled = centered(x, query[None])
    nearest = int(np.square(train-scaled).sum(axis=1).argmin())
    result = {
        'training_output_mean': y.mean(0),
        'nearest_training_endpoint': y[nearest],
        'matched_current_direct_krr': supervised_reader(x, y, query[None], rbf_kernel)[0],
        'swapped_series_direct_krr': supervised_reader(x, y, swapped[None], rbf_kernel)[0],
    }
    if clock_only:
        result['time_only_krr'] = supervised_reader(
            TRAIN_DAYS[:-step, None], y, np.array([[END]]), rbf_kernel,
        )[0]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    diagnostics = parser.add_mutually_exclusive_group()
    diagnostics.add_argument('--source-controls', action='store_true')
    diagnostics.add_argument('--clock-control', action='store_true')
    args = parser.parse_args()
    matrices, receipts, panel, gene_axis = panels()
    means = {identity: cell.mean(0) for identity, cell in matrices.items()}
    poison = {key: np.full(256, 1e8) if key[1] > END else value for key, value in means.items()}
    rows = []
    for series in ('C1', 'C2'):
        cells_now = matrices[series, END]
        cells_then = matrices[series, END-.5]
        other = matrices['C2' if series == 'C1' else 'C1', END]
        for horizon in (.5, 1.):
            scores = {}
            target = means[series, END+horizon]
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                a, b = rng.choice(len(cells_now), size=512, replace=False).reshape(2, 256)
                past = rng.choice(len(cells_then), size=256, replace=False)
                inputs = (cells_now[a].mean(0), cells_now[b].mean(0), cells_then[past].mean(0), horizon)
                if args.source_controls or args.clock_control:
                    pooled = (inputs[0] + inputs[1])/2
                    swapped = other[np.random.default_rng(seed).choice(len(other), size=512, replace=False)].mean(0)
                    arms = source_controls(means, pooled, swapped, horizon, clock_only=args.clock_control)
                    changed = source_controls(poison, pooled, swapped, horizon, clock_only=args.clock_control)
                    weights = None
                else:
                    arms, weights = predictions(means, *inputs)
                    changed, _ = predictions(poison, *inputs)
                for name, value in arms.items():
                    np.testing.assert_array_equal(value, changed[name])
                    scores.setdefault(name, []).append(float(np.sqrt(np.mean((value-target)**2))))
            rows.append({'sample_series': series, 'target_day': END+horizon, 'history_gate': weights,
                         'poison_max_difference': 0.,
                         'mean_RMSE_by_arm': {name: float(np.mean(errors)) for name, errors in scores.items()},
                         'RMSE_by_seed': scores})
    archive_sha = hashlib.sha256()
    with ARCHIVE.open('rb') as stream:
        for block in iter(lambda: stream.read(2**24), b''):
            archive_sha.update(block)
    report = {'accession': 'GSE115943', 'condition': 'Dox, authors’ sample labels',
              'archive_sha256': archive_sha.hexdigest(), 'gene_panel_sha256': hashlib.sha256(gene_axis[panel].tobytes()).hexdigest(),
              'input_sample_member_receipts': receipts, 'source_sha256': {
                  path.name: digest(path) for path in (HERE/'waddington.py', HERE/'run.py')},
              'n_features': len(panel), 'seeds': SEEDS, 'results': rows}
    step = 7 if args.clock_control else 6 if args.source_controls else 5
    destination = HERE / f'round-{step}.json'
    destination.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    for row in rows:
        print(row['sample_series'], row['target_day'], row['history_gate'],
              {name: round(error, 5) for name, error in row['mean_RMSE_by_arm'].items()})


if __name__ == '__main__':
    main()
