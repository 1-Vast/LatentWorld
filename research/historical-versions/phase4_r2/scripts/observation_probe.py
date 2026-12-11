import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from src.world.config import WorldConfig
from src.world.model import LatentWorld
from tabula_static_smoke import AutoEncoder


def inputs(root):
    return {key: np.load(root / f'{key}.npy', mmap_mode='r', allow_pickle=False)
            for key in ('x', 'donor', 'group', 'stage', 'observed')}


def folds(data, study, audit):
    donors, groups = data['donor'], data['group']
    if study == 'cuomo':
        return [('donor', i, np.isin(donors, sorted(set(donors))[i::5])) for i in range(5)]
    return [(axis, i, np.isin(field, row[key])) for axis, field, key in (
        ('strict_donor_pool', donors, 'test_donors'), ('donor_only', donors, 'test_donors'),
        ('pool_only', groups, 'test_pools')) for i, row in enumerate(audit[axis])]


def designs(data, eligible):
    key = list(zip(data['donor'], data['group'], data['stage']))
    buckets = {}
    for index in np.flatnonzero(eligible):
        buckets.setdefault(key[index], []).append(index)
    return {key: indices for key, indices in sorted(buckets.items()) if len(indices) >= 10}


@torch.no_grad()
def representations(data, root, atlas, seed, device, program_arms):
    observed = np.asarray(data['observed'])
    mean = atlas.mean(0)
    arms = ('ae', 'jepa','random_anchor','reactome_biological_anchor','reactome_random_anchor') if program_arms else ('ae','jepa','random_anchor')
    for arm in arms:
        config = WorldConfig.small(len(mean), anchor_programs=arm.endswith('_anchor'))
        model = AutoEncoder(len(mean)) if arm == 'ae' else LatentWorld(config)
        directory = f'{arm}_{seed}' if arm.startswith('reactome_') else f'r22_{arm}_{seed}'
        model.load_state_dict(torch.load(root / directory / 'best.pt', weights_only=True, map_location='cpu'))
        model.to(device).eval()
        vectors = []
        for start in range(0, len(data['x']), 256):
            x = np.array(data['x'][start:start+256])
            if arm == 'ae':
                x[:, ~observed] = mean[~observed]
                z = model.encoder(torch.as_tensor(x, device=device))
            else:
                values = torch.as_tensor(x[None], device=device)
                mask = torch.as_tensor(observed.copy(), device=device).expand_as(values)
                z = model.encoder(values, mask)[0][0]
            vectors.append(z.cpu().numpy())
        yield arm, np.concatenate(vectors)


def predict(x, y, train, test, method, setting):
    center, scale = x[train].mean(0), x[train].std(0)
    normalized = (x - center) / np.where(scale > 1e-5, scale, 1)
    alpha, factor = setting
    if method == 'ridge':
        kernel = normalized @ normalized[train].T / x.shape[1]
    else:
        distance = cdist(normalized, normalized[train], 'sqeuclidean')
        nonzero = distance[train][distance[train] > 0]
        bandwidth = np.median(nonzero) if len(nonzero) else 1
        kernel = np.exp(-distance / (bandwidth * factor))
    target_mean = y[train].mean(0)
    offset = y[train] - target_mean
    return kernel[test] @ np.linalg.solve(kernel[train] + alpha * np.eye(len(train)), offset) + target_mean


def run(args):
    data = inputs(args.data)
    audit = json.loads(args.audit.read_text(encoding='utf-8-sig'))['jerber']['rotations']
    atlas_file = np.load(args.atlas, allow_pickle=False)
    atlas = atlas_file['x'][atlas_file['role'] == 'train']
    panel = data['observed']
    atlas_panel = torch.from_numpy(atlas[:, panel])
    pca_mean = atlas_panel.mean(0)
    torch.manual_seed(71)
    _, _, pca_axes = torch.pca_lowrank(atlas_panel - pca_mean, q=24, center=False)
    stage_pairs = [('day0','day1'), ('day1','day2'), ('day2','day3'), ('day0','day2')] if args.study == 'cuomo' else [('D11','D30'), ('D30','D52'), ('D11','D52')]
    buckets = designs(data, np.ones(len(data['x']), dtype=bool))
    keys = list(buckets)
    by_key = {key: i for i, key in enumerate(keys)}
    rna = np.stack([data['x'][rows][:, panel].mean(0) for rows in buckets.values()]).astype(np.float64)
    variants = {'RNA': rna, 'PCA_Tabula': (rna - pca_mean.numpy()) @ pca_axes.numpy()}
    for arm, z in representations(data, args.models, atlas, args.seed, args.device, args.program_arms):
        variants[arm] = np.stack([z[rows].mean(0) for rows in buckets.values()]).astype(np.float64)
    if args.se600m:
        z = np.load(args.se600m, mmap_mode='r', allow_pickle=False)
        if z.ndim != 2 or len(z) != len(data['x']) or not np.isfinite(z).all():
            raise ValueError('Invalid SE-600M embedding')
        variants['SE600M'] = np.stack([z[rows].mean(0) for rows in buckets.values()]).astype(np.float64)
    records, manifest, selections = [], [], []
    for axis, fold, test_cells in folds(data, args.study, audit):
        for start, end in stage_pairs:
            pairs = [(by_key[donor, group, start], by_key[donor, group, end]) for donor, group, stage in keys
                     if stage == start and (donor, group, end) in by_key]
            left, right = np.asarray(pairs).T
            source_groups = [keys[i] for i in left]
            group_donors = np.array([key[0] for key in source_groups])
            group_context = np.array([key[1] for key in source_groups])
            heldout = np.array([test_cells[buckets[key][0]] for key in source_groups])
            assert all(np.all(test_cells[buckets[key]] == test_cells[buckets[key][0]]) for key in keys)
            train, test = np.flatnonzero(~heldout), np.flatnonzero(heldout)
            transition = f'{start}->{end}'
            manifest.append({'axis':axis,'fold':fold,'stage_pair':transition,
                             'train':[list(source_groups[i][:2]) for i in train],
                             'test':[list(source_groups[i][:2]) for i in test]})
            if len(train) < 3 or not len(test):
                continue
            actual, source = rna[right], rna[left]
            target = actual[test]

            def write(arm, pred):
                for row_id, estimate, truth, initial in zip(test, pred, target, source[test]):
                    rmse = np.linalg.norm(estimate-truth)/np.sqrt(len(truth))
                    delta_pred, delta_true = estimate-initial, truth-initial
                    def correlation(a,b):
                        a, b = a-a.mean(), b-b.mean()
                        norm = np.linalg.norm(a) * np.linalg.norm(b)
                        return float(a @ b / norm) if norm > 1e-10 else None
                    records.append({'study':args.study,'axis':axis,'fold':fold,'stage_pair':transition,'seed':args.seed,
                                    'donor':group_donors[row_id],'group':group_context[row_id],
                                    'source_cells':len(buckets[keys[left[row_id]]]), 'target_cells':len(buckets[keys[right[row_id]]]),
                                    'arm':arm,'rmse':rmse,'delta_rmse':rmse,'pearson':correlation(estimate,truth),
                                    'delta_correlation':correlation(delta_pred,delta_true), 'spearman':correlation(rankdata(estimate),rankdata(truth))})
            write('persistence', source[test])
            write('stage_mean', np.broadcast_to(actual[train].mean(0), target.shape))
            write('mean_shift', source[test]+(actual[train]-source[train]).mean(0))
            write('context_mean', np.stack([actual[train[group_context[train]==group_context[row]]].mean(0)
                 if (group_context[train]==group_context[row]).any() else actual[train].mean(0) for row in test]))
            inner_ids = group_context if axis == 'pool_only' and len(set(group_context[train])) >= 3 else group_donors
            inner = [np.isin(inner_ids, sorted(set(inner_ids[train]))[k::3]) for k in range(3)]
            for name, features in variants.items():
                x = features[left]
                for method in ('ridge','krr'):
                    settings = [(a,g) for a in (0.01,0.1,1,10) for g in ((1,) if method=='ridge' else (0.5,2))]
                    losses = []
                    for setting in settings:
                        errors = []
                        for test_mask in inner:
                            fit, val = train[~test_mask[train]],train[test_mask[train]]
                            if len(fit) and len(val):
                                error = np.mean((predict(x,actual,fit,val,method,setting)-actual[val])**2,axis=1)
                                errors.extend(error.tolist())
                        losses.append(np.mean(errors) if errors else float('inf'))
                    chosen = settings[int(np.argmin(losses))]
                    selections.append({'axis':axis,'fold':fold,'stage_pair':transition,'arm':f'{name}_{method}','setting':chosen})
                    write(f'{name}_{method}', predict(x,actual,train,test,method,chosen))
                    if method == 'ridge':
                        candidates = [test[(group_donors[test] != group_donors[i]) & (group_context[test] == group_context[i])] for i in test]
                        supported = np.array([len(rows) > 0 for rows in candidates])
                        if supported.any():
                            rng = np.random.default_rng(71+fold)
                            swapped = x.copy()
                            for i, rows in zip(test,candidates):
                                if len(rows):
                                    swapped[i] = x[rng.choice(rows)]
                            pred = predict(swapped,actual,train,test,method,chosen)
                            before = len(records)
                            write(f'{name}_ridge_source_swap', pred)
                            records[before:] = [row for row, keep in zip(records[before:], supported) if keep]
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (args.out/'selections.json').write_text(json.dumps(selections,indent=2)+'\n')
    with (args.out/'rows.csv').open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description='Frozen observational population forecasting probes')
    for name in ('data','audit','atlas','models','out'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--study', choices=('cuomo','jerber'), required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--se600m', type=Path)
    parser.add_argument('--program-arms', action='store_true')
    parser.add_argument('--device',default='cuda')
    run(parser.parse_args())



