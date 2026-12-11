import argparse
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from audit_data import column


def main():
    parser = argparse.ArgumentParser(description='Static within-section expression masking')
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    with h5py.File(args.data) as f:
        obs, mat = f['obs'], f['X']
        section, donor, x, y = (column(obs[k]) for k in ('library_key','donor_id','x','y'))
        verify = list(zip(donor, section))
        assert len(set(verify)) == len(set(section)) == 3
        xy = np.column_stack((x, y))
        features = column(f['var/_index'])
        assert len(set(features)) == len(features)
        raw = csr_matrix((mat['data'][:], mat['indices'][:], mat['indptr'][:]), shape=tuple(mat.attrs['shape'])).toarray()
    if not np.isfinite(xy).all() or not np.isfinite(raw).all() or (raw < 0).any():
        raise ValueError('Invalid input')
    sections = sorted(set(section))
    records, manifest = [], []
    for seed in (7, 17, 29):
        rng = np.random.default_rng(seed)
        hidden = np.sort(rng.choice(len(features), len(features)//5, replace=False))
        keep = np.setdiff1d(np.arange(len(features)), hidden)
        # Use only always-visible genes for the normalization denominator.
        total = raw[:, keep].sum(1, keepdims=True).clip(min=1)
        expr = np.log1p(1e3 * raw / total).astype(np.float64)
        observed_cells, targets, local, shuffled = {}, {}, {}, {}
        for name in sections:
            cells = np.flatnonzero(section == name)
            cells = cells[rng.permutation(len(cells))]
            ref, masked = cells[:len(cells)//2], cells[len(cells)//2:]
            nearest = cKDTree(xy[ref]).query(xy[masked], k=8)[1]
            # Permute assignment of complete neighborhoods within each section.
            shifted = nearest[rng.permutation(len(nearest))]
            observed_cells[name], targets[name] = ref, masked
            local[name] = expr[ref[nearest]][:, :, hidden].mean(1)
            shuffled[name] = expr[ref[shifted]][:, :, hidden].mean(1)
        manifest.append({'seed':seed,'hidden_genes':features[hidden].tolist(),'sections':{
            name:{'visible_cells':len(observed_cells[name]),'masked_cells':len(targets[name]),'donor':str(donor[targets[name][0]])}
            for name in sections}})
        for name in sections:
            train_sections = [s for s in sections if s != name]
            train = np.concatenate([targets[s] for s in train_sections])
            test = targets[name]
            y_train, y_test = expr[train][:,hidden], expr[test][:,hidden]
            x_train, x_test = expr[train][:,keep], expr[test][:,keep]
            train_local = np.concatenate([local[s] for s in train_sections])
            train_shuffle = np.concatenate([shuffled[s] for s in train_sections])
            preds = {'training_mean':np.broadcast_to(y_train.mean(0),y_test.shape), 'neighbor_mean':local[name],
                     'shuffled_neighbor_mean':shuffled[name]}
            for arm, fit, heldout in [('rna_ridge',x_train,x_test),
                         ('rna_neighbor_ridge',np.column_stack((x_train,train_local)),np.column_stack((x_test,local[name]))),
                         ('rna_shuffled_ridge',np.column_stack((x_train,train_shuffle)),np.column_stack((x_test,shuffled[name])))]:
                mu, sd = fit.mean(0), fit.std(0).clip(min=1e-4)
                fit, heldout = (fit-mu)/sd, (heldout-mu)/sd
                center = y_train.mean(0)
                gram = fit.T @ fit + 0.01*len(train)*np.eye(fit.shape[1])
                preds[arm] = heldout @ np.linalg.solve(gram,fit.T @ (y_train-center)) + center
            for arm, prediction in preds.items():
                records.append({'seed':seed,'section':name,'arm':arm,'masked_cells':len(test),'hidden_genes':len(hidden),
                                'rmse':float(np.mean((prediction-y_test)**2)**0.5)})
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out/'spatial.json').write_text(json.dumps({'data_sha256':sha256(args.data.read_bytes()).hexdigest(),
                        'script_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),
                        'mask_manifest':manifest,'records':records},indent=2)+'\n')


if __name__ == '__main__':
    main()
