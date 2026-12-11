"""Reaggregate archived section-four evidence with the Python standard library."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import tarfile


HERE = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = HERE.parents[2] / 'Virtual-Cell-World-Model/research/09_parallel_latent_line/archive.tar.gz'
RECORDS = 'evidence/records/'


def audit(path):
    member_hashes = {}
    with tarfile.open(path) as archive:
        def record(name, csv_table=False):
            member = RECORDS + name
            raw = archive.extractfile(member).read()
            member_hashes[member] = sha256(raw).hexdigest()
            text = raw.decode('utf-8')
            return list(csv.DictReader(text.splitlines())) if csv_table else json.loads(text)

        verification = record('verification.json')
        scores = [row for row in record('scores.csv', csv_table=True)
                  if row['split'] == 'test' and row['horizon'] == '1']
        transfer = {}
        for row in scores:
            if row['arm'] in ('drug_transfer', 'drug_reset') and row['method'] == 'model':
                key = (int(row['fold']), int(row['seed']))
                transfer.setdefault(key, {})[row['arm']] = row
        comparisons = []
        temporal = []
        for (fold, seed), rows in sorted(transfer.items()):
            reset, inherit = rows['drug_reset'], rows['drug_transfer']
            comparisons.append({'fold': fold, 'seed': seed,
                                'pearson_delta': float(inherit['delta_pearson'])-float(reset['delta_pearson']),
                                'endpoint_rmse_delta': float(inherit['endpoint_rmse'])-float(reset['endpoint_rmse'])})
        for fold in verification['folds']:
            index = fold['fold']
            pool = next(pool for pool, split in fold['prepared']['jerber']['split_by_pool'].items()
                        if split == 'test')
            models = {row['method']: row for row in scores if row['arm'] == 'one_step'
                      and row['fold'] == str(index) and row['seed'] == '7'}
            temporal.append({
                'fold': index, 'pool': pool, 'relations': int(models['model']['pairs']),
                'model_rna_rmse': float(models['model']['endpoint_rmse']),
                'phase_mean_rna_rmse': float(models['condition_mean']['endpoint_rmse']),
                'model_latent_rmse': float(models['model']['latent_endpoint_rmse']),
                'identity_latent_rmse': float(models['identity']['latent_endpoint_rmse']),
            })
        latent_records = record('latent-baselines.json')
        for item in temporal:
            latent_row = next(row for row in latent_records if row['fold'] == item['fold']
                              and row['arm'] == 'one_step' and row['seed'] == 7)
            item['phase_mean_latent_rmse'] = latent_row['methods']['condition_mean']['mean']

        diagnosis = record('pool-diagnosis_f2.json')
        bypass_rows = [row for row in diagnosis['rows'] if row['unit'] == 'pool5' and row['condition'] == 'D30-D52']
        bypass = {'pairs': len(bypass_rows),
                  'phase_mean': mean(row['condition_mean_rmse'] for row in bypass_rows),
                  'add_source_offset': mean(row['condition_plus_source_bypass_rmse'] for row in bypass_rows)}
        se = record('state-se-verification.json')['endpoint_rmse_by_unit']
        confirmation = record('confirmation.json')
        rna = {row['pool']: row['endpoint_rmse'] for row in confirmation['scores']
               if row['head'] == 'rna' and row['method'] == 'kernel_ridge'
               and row['condition'] == 'all' and row['pool'] != 'all'}
        jerber = {pool: {'phase_mean': scores['condition_mean'], 'se_krr': scores['kernel_ridge'], 'rna_krr': rna[pool]}
                  for pool, scores in se.items()}
        cuomo = record('state-interchange-cuomo.json')
        cuomo_extra = record('external-20261128/round1-cuomo-latent.json')
        means = {}
        for method in ('rollout', 'restart', 'interchange', 'latent-interchange'):
            available = cuomo_extra if method == 'latent-interchange' else cuomo
            rows = [row for row in available['rows'] if row['method'] == method]
            means[method] = {name: mean(row[name] for row in rows) for name in ('rna', 'rna_gap', 'se_mean')}
        drug = record('drug-basis-projection.json')
        continuation = record('external-20261128/round23-continuation-test-by-drug.csv', csv_table=True)
        stage2 = {method: mean(float(row['rna_rmse']) for row in continuation if row['method'] == method)
                  for method in sorted({row['method'] for row in continuation})}
        direction = record('condition-specificity/neural-contrast.csv', csv_table=True)
        return {
            'archive_sha256': sha256(path.read_bytes()).hexdigest(), 'members_sha256': member_hashes,
            'v0_jerber': temporal, 'v0_sciplex3': comparisons,
            'increase_in_delta_pearson': sum(row['pearson_delta'] > 0 for row in comparisons),
            'decrease_in_endpoint_rmse': sum(row['endpoint_rmse_delta'] < 0 for row in comparisons),
            'pool5_bypass': bypass, 'jerber_pools_10_12': jerber,
            'jerber_equal_pool_macro': {key: mean(row[key] for row in jerber.values())
                                       for key in ('phase_mean', 'se_krr', 'rna_krr')},
            'cuomo': {'macro_over_seeds': means, 'direct_baselines': cuomo['baselines'], 'split': cuomo['splits'],
                      'midpoint_source_check': record('interchange-middle-pairing.json')['metrics']},
            'stage2': {'rna_macro_from_per_drug_csv': stage2,
                       'basis_projection_archived_summary_only': drug['summary'],
                       'vehicle_mean_over_seed_replicate': {
                           key: mean(row[key] for row in drug['vehicles'])
                           for key in ('initial_reconstruction', 'persist', 'frozen_transition', 'anchored_transition')},
                       'fixed_control_joint_split_comparison': [row for row in direction if row['method'] in ('joint', 'split')]},
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument('--out', type=Path, default=HERE/'history-receipt.json')
    args = parser.parse_args()
    result = audit(args.archive)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
