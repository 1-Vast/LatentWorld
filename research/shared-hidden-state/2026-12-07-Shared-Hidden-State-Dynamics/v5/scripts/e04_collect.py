"""Write aggregate E04 evidence without copying rows of expression or checkpoint tensors."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from e04_prepare import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    root = args.root
    output = root / 'evidence'
    output.mkdir(exist_ok=True)
    arms = {}
    for metrics in sorted((root / 'results').glob('*/metrics.jsonl')):
        folder = metrics.parent
        rows = [json.loads(line) for line in metrics.read_text(encoding='utf-8').splitlines()]
        if folder.name == 'a2-mix-818188-s19' or not rows or rows[0]['step'] != 0:
            continue
        arms[folder.name] = {'initial': rows[0], 'milestones': [row for row in rows if row['step'] in (100, 1000, 5000, 10000, 20000)],
                             'last': rows[-1], 'curve': [{key: row[key] for key in ('step', 'mask_log1p_rmse', 'mask_norm_mse', 'full_log1p_rmse', 'effective_rank')} for row in rows],
                             'checkpoint': str(folder / 'latest.pt'),
                             'train_rows_sha256': sha256(folder / 'train_rows.npy'), 'full_metrics': str(metrics)}
        if (folder / 'latest.pt').exists():
            arms[folder.name]['latest_checkpoint_sha256'] = sha256(folder / 'latest.pt')
    (output / 'training_summary.json').write_text(json.dumps(arms, indent=2) + '\n', encoding='utf-8')
    for name in ('data', 'data_aida', 'data_hbca_ar', 'data_mix_adult'):
        if not (root / name / 'manifest.json').exists():
            continue
        with np.load(root / name / 'metadata.npz') as meta:
            groups, counts = np.unique(np.stack([meta['split'], meta['donor'], meta['sample'], meta['tissue']], axis=1), axis=0, return_counts=True)
            donors, samples, tissues = [meta[key + '_names'] for key in ('donor', 'sample', 'tissue')]
        with (output / f'{name}_sample_split.tsv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle, delimiter='\t', lineterminator='\n')
            writer.writerow(['split', 'donor', 'sample', 'tissue', 'cells'])
            writer.writerows((['train', 'validation', 'test', 'excluded'][part], donors[donor], samples[sample], tissues[tissue], int(n))
                             for (part, donor, sample, tissue), n in zip(groups, counts))


if __name__ == '__main__':
    main()
