"""Independent NumPy scoring of saved particle predictions."""
import argparse
import json
from pathlib import Path

import numpy as np


def score(out):
    results = {}
    for cohort in ('Cuomo','Jerber'):
        with np.load(out/cohort/'truth.npz') as data:
            directions = data['dirs'].astype(float)
            groups = data['groups']
            truth = np.sort(data['target'] @ directions, axis=1)
        def aggregate(x):
            values = {str(g): float(x[groups == g].mean()) for g in np.unique(groups)}
            return dict(macro=float(np.mean(list(values.values()))), groups=values)
        results[cohort] = rows = {}
        for path in sorted((out/cohort).glob('[0-9]*.npz')):
            with np.load(path) as a:
                residual = {k: np.sort(a[k] @ directions, axis=1) - truth for k in a.files}
            squared = {k: (r*r).mean(axis=(1,2)) for k,r in residual.items()}
            pp, mp, pm, mm = (squared[k] for k in ('pp','mp','pm','mm'))
            displacement = residual['pp'] - residual['mm']
            energy = (displacement**2).mean(axis=(1,2))
            cross = 2 * (displacement * residual['mm']).mean(axis=(1,2))
            np.testing.assert_allclose(pp-mm, energy+cross, atol=1e-12, rtol=0)
            mean = .5*((mp-pp)+(mm-pm))
            covariance = .5*((pm-pp)+(mm-mp))
            np.testing.assert_allclose(mean+covariance,mm-pp,atol=1e-12,rtol=0)
            rows[path.stem] = {'rmse': {k: aggregate(np.sqrt(v)) for k,v in squared.items()},
                               'mse': {k:aggregate(v) for k,v in {
                                   'mean_effect':mean, 'covariance_effect':covariance,
                                   'interaction':mm-mp-pm+pp, 'displacement':energy,
                                   'cross_term':cross, 'restart_minus_open':mm-pp}.items()}}
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    print(json.dumps(score(args.out), indent=2))
