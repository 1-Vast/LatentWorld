"""Donor-isolated RNA baselines for one observed Parse endpoint."""
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np
import torch
from src.world.config import WorldConfig
from src.world.model import LatentWorld
from scipy.sparse import csr_matrix

from audit_data import column
from observation_data import digest
from observation_probe import predict


def run(args):
    started = perf_counter()
    audit = json.loads(args.audit.read_text(encoding='utf-8-sig'))
    if digest(args.data) != audit['data_sha256']:
        raise ValueError('Unexpected Parse input hash')
    with np.load(args.atlas, allow_pickle=False) as atlas:
        panel = atlas['genes'].astype(str)
    with h5py.File(args.tabula) as tabula:
        genes = column(tabula['raw/var/_index'])
        names = column(tabula['raw/var/feature_name'])
    symbols = dict(zip(genes, names))
    multiplicity = Counter(names)
    donors = sorted(audit['folds'][0]['train_donors'] + audit['folds'][0]['test_donors'])
    arms = ('PBS','cytokine')
    models = {}
    checkpoint_hashes = {}
    if args.models:
        for seed in (7, 17, 29):
            checkpoint = args.models / f'reactome_biological_anchor_{seed}/best.pt'
            model = LatentWorld(WorldConfig.small(len(panel)))
            model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
            models[seed] = model.encoder.to(args.device).requires_grad_(False).eval()
            checkpoint_hashes[str(seed)] = digest(checkpoint)
    with h5py.File(args.data) as source:
        names = column(source['var/_index'])
        if len(set(names)) != len(names):
            raise ValueError('Duplicate Parse symbols')
        index = {name: pos for pos,name in enumerate(names)}
        genes = [gene for gene in panel if multiplicity[symbols[gene]] == 1 and symbols[gene] in index]
        features = [index[symbols[gene]] for gene in genes]
        measured = np.isin(panel, genes)
        assert panel[measured].tolist() == genes
        matrix = source['X']
        pointers = matrix['indptr'][:]
        donor_ids = column(source['obs/donor'])
        treatments = column(source['obs/treatment'])
        samples = column(source['obs/sample'])
        seen = Counter(zip(donor_ids,samples,treatments))
        expected = Counter({(s['donor'],s['sample'],s['treatment']):s['cells'] for s in audit['sample_counts']})
        if seen != expected:
            raise ValueError('Sample manifest mismatch')
        unit_index = {(d,a):i for i,(d,a) in enumerate((d,a) for d in donors for a in arms)}
        units = np.array([unit_index[key] for key in zip(donor_ids,treatments)])
        sums = np.zeros((len(unit_index),len(features)),dtype=np.float64)
        sample_rows = {}
        if args.clouds:
            rng = np.random.default_rng(71)
            sample_rows = {u: np.sort(rng.choice(np.flatnonzero(units == u), 512, replace=False)) for u in range(len(unit_index))}
            row_to_position = {int(row): (u, j) for u, rows in sample_rows.items() for j, row in enumerate(rows)}
            clouds = np.empty((len(unit_index), 512, len(panel)), dtype=np.float32)
        latent_sums = {seed: np.zeros((len(unit_index), 24)) for seed in models}
        observed = torch.tensor(measured, device=args.device)[None, None] if models else None
        for start in range(0,len(units),1024):
            end = min(start+1024,len(units))
            offset,stop = pointers[[start,end]]
            values = matrix['data'][offset:stop]
            if not np.isfinite(values).all() or np.any(values < 0) or np.any(values != np.trunc(values)):
                raise ValueError('Invalid count input')
            batch = csr_matrix((values,matrix['indices'][offset:stop],pointers[start:end+1]-offset),shape=(end-start,len(names)))
            totals = np.asarray(batch.sum(1,dtype=np.float64)).ravel()
            if np.any(totals <= 0):
                raise ValueError('Zero full-library total')
            selected = np.log1p(batch[:,features].toarray() * (1e4/totals[:,None]))
            batch_units = units[start:end]
            for unit in np.unique(batch_units):
                sums[unit] += selected[batch_units == unit].sum(0)
            if args.clouds:
                for row in range(start, end):
                    if row in row_to_position:
                        u, j = row_to_position[row]
                        clouds[u, j, measured] = selected[row-start]
                        clouds[u, j, ~measured] = 0
            if models:
                padded = np.zeros((end-start, len(panel)), dtype=np.float32)
                padded[:, measured] = selected
                with torch.inference_mode():
                    for seed, encoder in models.items():
                        vectors = []
                        for chunk in np.array_split(padded, 4):
                            values = torch.as_tensor(chunk, device=args.device)[None]
                            z, _ = encoder(values, observed.expand_as(values))
                            vectors.append(z[0].cpu().numpy())
                        vectors = np.concatenate(vectors)
                        if not np.isfinite(vectors).all():
                            raise ValueError('Nonfinite frozen embedding')
                        for unit in np.unique(batch_units):
                            latent_sums[seed][unit] += vectors[batch_units == unit].sum(0, dtype=np.float64)
    means = sums / np.bincount(units)[:,None]
    reference, target = means[::2],means[1::2]
    records, selections = [], []
    for fold, split in enumerate(audit['folds']):
        train,test = (np.array([donors.index(name) for name in split[k]]) for k in ('train_donors','test_donors'))
        preds = {'persistence':reference[test],
                 'stage_mean':np.broadcast_to(target[train].mean(0),target[test].shape),
                 'mean_shift':reference[test]+(target[train]-reference[train]).mean(0)}
        for method in ('ridge','krr'):
            grid = [(a,g) for a in (0.01,0.1,1,10) for g in ((1,) if method=='ridge' else (0.5,2))]
            best = min(grid,key=lambda p: np.mean([np.square(predict(reference,target,train[train!=i],np.array([i]),method,p)-target[i]).mean() for i in train]))
            selections.append({'fold':fold,'method':method,'alpha':best[0],'bandwidth_factor':best[1]})
            preds[f'RNA_{method}'] = predict(reference,target,train,test,method,best)
        for seed, total in latent_sums.items():
            latent_ref = (total / np.bincount(units)[:, None])[::2]
            for method in ('ridge', 'krr'):
                grid = [(a, g) for a in (0.01, 0.1, 1, 10) for g in ((1,) if method == 'ridge' else (0.5, 2))]
                best = min(grid, key=lambda p: np.mean([
                    np.square(predict(latent_ref, target, train[train != i], np.array([i]), method, p)-target[i]).mean()
                    for i in train]))
                name = f'latent_{method}'
                selections.append({'fold':fold,'method':name,'seed':seed,'alpha':best[0],'bandwidth_factor':best[1]})
                prediction = predict(latent_ref,target,train,test,method,best)
                for i, pred in zip(test, prediction):
                    records.append({'fold':fold,'donor':donors[i],'arm':name,'seed':seed,
                                    'rmse':float(np.mean((pred-target[i])**2)**0.5)})
        for name, prediction in preds.items():
            for i, pred in zip(test,prediction):
                records.append({'fold':fold,'donor':donors[i],'arm':name,'rmse':float(np.mean((pred-target[i])**2)**0.5)})
    args.out.mkdir(parents=True,exist_ok=False)
    if args.clouds:
        np.savez_compressed(args.out/'clouds.npz', x=clouds, observed=measured, donors=donors,
                            means=means, genes=panel, rows=np.stack(list(sample_rows.values())))
    receipt = {'study':'Parse 100K','source':'same-endpoint PBS reference','condition':'published fixed endpoint',
               'scale':'log1p(CP10k) whole-library denominator','features':genes,'cells':len(units),
               'input_sha256':audit['data_sha256'],'split_manifest_sha256':digest(args.audit),
               'tabula_sha256':digest(args.tabula),'atlas_sha256':digest(args.atlas),
               'script_sha256':digest(Path(__file__)), 'selections':selections,'rows':records,
               'seconds':perf_counter()-started,'checkpoint_hashes':checkpoint_hashes}
    (args.out/'receipt.json').write_text(json.dumps(receipt,allow_nan=False,indent=2)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('audit','atlas','tabula','data','out'):
        cli.add_argument('--'+name,type=Path,required=True)
    cli.add_argument('--clouds', action='store_true')
    cli.add_argument('--models', type=Path)
    cli.add_argument('--device', default='cpu')
    run(cli.parse_args())

