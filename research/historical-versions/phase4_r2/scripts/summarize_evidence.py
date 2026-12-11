import csv
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
continuation = root / 'results/continuation'


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    fields = list(dict.fromkeys(field for row in rows for field in row))
    with path.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


baselines = []
ablations = []
for row in read_csv(root / 'results/r21_summary.csv'):
    entry = {'stage':'R2.1','study':'abstract','n_seeds':3,'n_units':2,'unit':'condition',**row}
    baselines.append(entry)
    if row['arm'].startswith('O') or not row['arm'].startswith('S'):
        ablations.append(entry)
legacy = defaultdict(list)
for path in (root/'results/r21_full').glob('legacy_seed_*.json'):
    metrics = json.loads(path.read_text())['primary_metrics']
    for arm in ('model', 'no_action', 'action_shuffle', 'source_swap', 'action_only_ridge'):
        legacy[arm].append((metrics[f'{arm}_mean_rmse'], metrics[f'{arm}_energy']))
for arm, measures in legacy.items():
    rmse, energy = zip(*measures)
    ablations.append({'stage':'R2.1 legacy evaluator','study':'abstract','arm':arm,'n_units':2,'unit':'condition',
                      'n_seeds':len(rmse),'rmse_mean':mean(rmse),'rmse_sd':stdev(rmse),
                      'energy_mean':mean(energy),'energy_sd':stdev(energy)})

for path in sorted((root/'results/optimization_full').glob('seed_*.json')):
    result = json.loads(path.read_text())
    for fit in result['fits']:
        conditions = defaultdict(list)
        for row in fit['rows']:
            conditions[row['condition']].append(row['rmse'])
        entry = {'stage':'R2.1 optimization','study':'abstract','arm':fit['arm'],
                 'information':fit['information'],'seed':fit['seed'],'n_units':len(conditions),
                 'unit':'condition','rmse_mean':mean(mean(rows) for rows in conditions.values())}
        baselines.append(entry)
        ablations.append(entry)
for path in sorted((root/'results').glob('reactome_*_*/receipt.json')):
    row = json.loads(path.read_text())
    baselines.append({'stage':'R2.2 Reactome','study':'Tabula','arm':row['arm'],'seed':row['seed'],
                      'n_units':len(row['test_donor_rmse']),'unit':'donor',
                      'rmse_mean':row['test_rmse'],'effective_rank':row['effective_rank']})

static = defaultdict(list)
for path in continuation.glob('r22_*/receipt.json'):
    row = json.loads(path.read_text())
    static[row['arm']].append(row)
    baselines.append({'stage':'R2.2 Pilot-A','study':'Tabula','arm':row['arm'],'seed':row['seed'],
                      'n_units':len(row['test_donor_rmse']),'unit':'donor',
                      'rmse_mean':row['test_rmse'],'effective_rank':row['effective_rank']})
for row in read_csv(root/'results/r22_smoke_summary.csv'):
    baselines.append({'stage':'R2.2 Smoke','study':'Tabula','arm':row['model'],'seed':row['seed'],
                      'rmse_mean':row['rmse'],'masked_rmse':row['masked_rmse']})
for arm, rows in static.items():
    print(arm, mean(r['test_rmse'] for r in rows), stdev(r['test_rmse'] for r in rows))

metrics = ('rmse','delta_rmse','pearson','spearman','delta_correlation')
units = defaultdict(lambda: defaultdict(list))
paired_swap = defaultdict(list)
for path in sorted(continuation.glob('r23_*/rows.csv')):
    rows = read_csv(path)
    program_run = path.parent.name.startswith('r23_reactome_')
    external_run = path.parent.name.startswith('r23_se_')
    key_fields = ('study','axis','stage_pair','fold','seed','donor','group')
    lookup = {tuple(row[k] for k in key_fields) + (row['arm'],):float(row['rmse']) for row in rows}
    for row in rows:
        if program_run and not row['arm'].startswith('reactome_'):
            continue
        if external_run and not row['arm'].startswith('SE600M_'):
            continue
        if row['arm'].endswith('_source_swap'):
            keys = tuple(row[k] for k in key_fields)
            change = float(row['rmse']) - lookup[(*keys,row['arm'].removesuffix('_source_swap'))]
            paired_swap[(*keys[:5],row['arm'],row['donor'])].append(change)
            continue
        for stage in ('all',row['stage_pair']):
            slices = [('all',row['donor'])]
            if row['axis'] == 'strict_donor_pool':
                slices.append((row['fold'],row['donor']))
            for fold, unit in slices:
                values = units[row['study'],row['axis'],stage,fold,row['arm'],row['seed'],unit]
                for metric in metrics:
                    if row[metric]:
                        values[metric].append(float(row[metric]))
                keys = tuple(row[k] for k in key_fields)
                values['paired_vs_rna_krr'].append(float(row['rmse']) - lookup[(*keys,'RNA_krr')])

seeds = defaultdict(lambda: defaultdict(list))
for (*key, unit), values in units.items():
    for metric, scores in values.items():
        seeds[tuple(key)][metric].append(mean(scores))
summary = defaultdict(list)
for (*key, seed), values in sorted(seeds.items()):
    study,axis,stage,fold,arm = key
    entry = {'stage':'R2.3','study':study,'axis':axis,'stage_pair':stage,'fold':fold,
             'arm':arm,'seed':seed,'n_units':len(values['rmse']),'unit':'donor'}
    entry.update({f'{k}_mean':mean(v) for k,v in values.items()})
    summary[tuple(key)].append(entry)
for key, rows in summary.items():
    values = {k:v for k,v in rows[0].items() if k != 'seed'}
    values['n_seeds'] = len(rows)
    for metric in (*metrics,'paired_vs_rna_krr'):
        column = f'{metric}_mean'
        data = [row[column] for row in rows if column in row]
        if data:
            values[column] = mean(data)
            if len(data) > 1:
                values[f'{metric}_sd'] = stdev(data)
    persistence = summary[(*key[:-1],'persistence')]
    values['skill_vs_persistence'] = 1 - values['rmse_mean']/mean(row['rmse_mean'] for row in persistence)
    baselines.append(values)
    baselines.extend(rows)
for key, values in sorted(paired_swap.items()):
    study,axis,stage,fold,seed,arm,donor=key
    ablations.append({'stage':'R2.3','study':study,'axis':axis,'stage_pair':stage,'fold':fold,
                      'seed':seed,'arm':arm,'donor':donor,'n_matched_groups':len(values),
                      'paired_rmse_change':mean(values)})
spatial = json.loads((continuation/'spatial.json').read_text())
for row in spatial['records']:
    entry = {'stage':'R2.5','study':'Xenium brain','unit':'section','n_units':1,
             'seed':row['seed'],'fold':row['section'],'arm':row['arm'],'rmse_mean':row['rmse']}
    baselines.append(entry)
    if 'shuffled' in row['arm']:
        ablations.append(entry)
parse_path = continuation/'parse_rna_receipt.json'
if parse_path.exists():
    by_arm = defaultdict(list)
    for row in json.loads(parse_path.read_text())['rows']:
        baselines.append({'stage':'R2.4','study':'Parse 100K','arm':row['arm'],
                          'fold':row['fold'],'unit':'donor','donor':row['donor'],
                          'n_units':1,'rmse_mean':row['rmse']})
        by_arm[row['arm']].append(row['rmse'])
    for arm, values in by_arm.items():
        baselines.append({'stage':'R2.4','study':'Parse 100K','arm':arm,'unit':'donor',
                          'n_units':len(values),'rmse_mean':mean(values),'rmse_sd':stdev(values)})
parse_latent_path = continuation/'parse_frozen_receipt.json'
if parse_latent_path.exists():
    by_seed = defaultdict(list)
    for row in json.loads(parse_latent_path.read_text())['rows']:
        if 'seed' not in row:
            continue
        arm, seed = row['arm'], row['seed']
        baselines.append({'stage':'R2.4','study':'Parse 100K','arm':arm,'seed':seed,
                          'fold':row['fold'],'unit':'donor','donor':row['donor'],
                          'n_units':1,'rmse_mean':row['rmse']})
        by_seed[arm,seed].append(row['rmse'])
    by_arm = defaultdict(list)
    for (arm,seed), values in by_seed.items():
        baselines.append({'stage':'R2.4','study':'Parse 100K','arm':arm,'seed':seed,'unit':'donor',
                          'n_units':len(values),'rmse_mean':mean(values)})
        by_arm[arm].append(mean(values))
    for arm, values in by_arm.items():
        baselines.append({'stage':'R2.4','study':'Parse 100K','arm':arm,'unit':'donor',
                          'n_units':12,'n_seeds':len(values),'rmse_mean':mean(values),'rmse_sd':stdev(values)})
predictor_scores = defaultdict(list)
for source in sorted((continuation/'parse_predictor').glob('seed_*.json')):
    result = json.loads(source.read_text())
    for fold in result['folds']:
        for row in fold['rows']:
            entry = {'stage':'R2.4 sampled means','study':'Parse 100K','arm':row['arm'],
                     'seed':result['seed'],'fold':fold['fold'],'donor':row['donor'],
                     'unit':'donor','n_units':1,'rmse_mean':row['rmse']}
            baselines.append(entry)
            predictor_scores[row['arm']].append(entry)
for arm, rows in predictor_scores.items():
    baselines.append({'stage':'R2.4 sampled means','study':'Parse 100K','arm':arm,'unit':'donor',
                      'n_units':len({row['donor'] for row in rows}),'n_seeds':len({row['seed'] for row in rows}),
                      'rmse_mean':mean(row['rmse_mean'] for row in rows)})
distribution = defaultdict(list)
for source in sorted((continuation/'parse_distribution').glob('seed_*.json')):
    result = json.loads(source.read_text())
    individual = defaultdict(list)
    for fold in result['folds']:
        for row in fold['rows']:
            individual[row['arm'], result['donor_order'][row['donor_index']]].append(row)
    for (arm, donor), repeats in individual.items():
        scores = {f'{metric}_mean':mean(row[metric] for row in repeats)
                  for metric in ('energy','rmse','variance_rmse')}
        entry = {'stage':'R2.4 distribution','study':'Parse 100K','arm':arm,'seed':result['seed'],
                 'donor':donor,'unit':'donor','n_units':1,**scores}
        baselines.append(entry)
        ablations.append(entry)
        distribution[arm].append(entry)
for arm, rows in distribution.items():
    baselines.append({'stage':'R2.4 distribution','study':'Parse 100K','arm':arm,'unit':'donor',
                      'n_units':len({row['donor'] for row in rows}),'n_seeds':len({row['seed'] for row in rows}),
                      **{key:mean(row[key] for row in rows) for key in ('energy_mean','rmse_mean','variance_rmse_mean')}})
parse_external = continuation / 'parse_se600m_receipt.json'
if parse_external.exists():
    external_scores = defaultdict(list)
    for row in json.loads(parse_external.read_text())['rows']:
        entry = {'stage':'R2.4 sampled frozen probe','study':'Parse 100K','unit':'donor',
                 'n_units':1,'fold':row['fold'],'donor':row['donor'],'arm':row['arm'],'rmse_mean':row['rmse']}
        baselines.append(entry)
        external_scores[row['arm']].append(row['rmse'])
    for arm, values in external_scores.items():
        baselines.append({'stage':'R2.4 sampled frozen probe','study':'Parse 100K','unit':'donor',
                          'n_units':len(values),'arm':arm,'rmse_mean':mean(values)})

replay = defaultdict(list)
replay_metrics = ('energy', 'centered_energy', 'mmd2', 'sliced_w1', 'rmse', 'variance_rmse', 'negative_fraction')
for source in sorted((continuation / 'parse_generator_replay').glob('seed_*.json')):
    result = json.loads(source.read_text())
    for fold in result['folds']:
        donor_scores = defaultdict(list)
        for row in fold['rows']:
            donor_scores[row['arm'], row['donor']].append(row)
        for (arm, donor), draws in donor_scores.items():
            entry = {'stage':'R2.4 structured anchor replay','study':'Parse 100K','unit':'donor',
                     'n_units':1,'fold':fold['fold'],'donor':donor,'arm':arm,'seed':result['seed'],
                     **{f'{key}_mean':mean(row[key] for row in draws) for key in replay_metrics}}
            baselines.append(entry)
            ablations.append(entry)
            replay[arm].append(entry)
for arm, rows in replay.items():
    baselines.append({'stage':'R2.4 structured anchor replay','study':'Parse 100K','unit':'donor',
                      'n_units':len({row['donor'] for row in rows}),
                      'n_seeds':len({row['seed'] for row in rows}),'arm':arm,
                      **{f'{key}_mean':mean(row[f'{key}_mean'] for row in rows) for key in replay_metrics}})

diagnostics = continuation / 'tabula_diagnostics/summary.csv'
if diagnostics.exists():
    for row in read_csv(diagnostics):
        entry = {'stage':'R2.2 static diagnostic','study':'Tabula Sapiens','unit':'held-out cell matrix',
                 'n_units':2,'arm':row['arm'],'seed':row['seed'],'mode':row['mode'],
                 'rmse_mean':row['rmse'],'effective_rank':row['effective_rank'],
                 'gene_pearson_mean':row['gene_pearson_mean'],'cell_pearson_mean':row['cell_pearson_mean']}
        baselines.append(entry)
structured = continuation/'spatial_structured.json'
for stage, source, rows_key, include in (
    ('R2.5 structured', structured, 'records', None),
    ('R2.5 matched graph', continuation/'spatial_matched/receipt.json', 'records',
     {'degree_rewired', 'composition_matched'}),
    ('R2.5 simple graph aggregation', continuation/'spatial_graph_baseline.json', 'rows', None),
):
    if not source.exists():
        continue
    for row in json.loads(source.read_text())[rows_key]:
        if include is not None and row['arm'] not in include:
            continue
        entry = {'stage':stage,'study':'Xenium brain','unit':'section','n_units':1,
                 'seed':row['seed'],'fold':row['section'],'arm':row['arm'],'rmse_mean':row['rmse']}
        baselines.append(entry)
        if stage != 'R2.5 simple graph aggregation':
            ablations.append(entry)
write_csv(root/'BASELINE_COMPARISON.csv',baselines)
write_csv(root/'ABLATION_RESULTS.csv',ablations)

fig, ax = plt.subplots(figsize=(8,4.5), layout='constrained')
for arm, rows in sorted(static.items()):
    curves = [r['curve'] for r in rows]
    steps = [row['step'] for row in curves[0]]
    values = [[row['val_rmse'] for row in curve] for curve in curves]
    ax.plot(steps, [mean(v) for v in zip(*values)], label=arm)
ax.set(xlabel='Optimizer step',ylabel='Validation RMSE',title='Tabula Sapiens Pilot-A')
ax.legend(frameon=False)
fig.savefig(root/'figures/tabula_validation.png', dpi=175)

fig, ax = plt.subplots(figsize=(8,4.5), layout='constrained')
names = ['PCA_Tabula_krr','ae_krr','jepa_krr','random_anchor_krr']
for i, (study,axis) in enumerate((('cuomo','donor'),('jerber','donor_only'),('jerber','pool_only'),('jerber','strict_donor_pool'))):
    ref = mean(row['rmse_mean'] for row in summary[study,axis,'all','all','RNA_krr'])
    y = [100 * (mean(row['rmse_mean'] for row in summary[study,axis,'all','all',arm])/ref-1) for arm in names]
    ax.scatter([j + (i-1.5)*0.10 for j in range(len(y))],y,label=f'{study} / {axis}')
ax.axhline(0,color='0.5',linewidth=1)
ax.set(xticks=range(len(names)),xticklabels=['PCA','AE','JEPA','Random anchor'],ylabel='RMSE relative to RNA + KRR (%)',title='Frozen observational prediction probes')
ax.legend(frameon=False)
fig.savefig(root/'figures/probe_relative_rmse.png',dpi=175)

fig, ax = plt.subplots(figsize=(7,4), layout='constrained')
for i,(arm, rows) in enumerate(sorted(static.items())):
    ax.scatter([i]*len(rows),[r['effective_rank'] for r in rows])
ax.set(xticks=range(len(static)), xticklabels=sorted(static), ylabel='Effective rank', title='Test latent covariance, 24 coordinates')
fig.savefig(root/'figures/tabula_effective_rank.png',dpi=175)

