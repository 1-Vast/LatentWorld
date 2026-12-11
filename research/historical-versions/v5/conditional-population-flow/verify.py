"""Recalculate all scored outputs using archived arrays and NumPy."""
import argparse
import json
from pathlib import Path

import numpy as np


def main(folder):
    result = json.loads((folder/'results.json').read_text(encoding='utf8'))
    sensitivity = {}
    checked = 0
    max_error = 0.
    for cohort, seeds in result['cohorts'].items():
        sensitivity[cohort] = {}
        with np.load(folder/cohort/'truth.npz') as truth:
            groups = truth['groups']
            directions = truth['dirs'].astype('float64')
            for seed, variants in seeds.items():
                for variant, record in variants.items():
                    with np.load(folder/cohort/f'{seed}-{variant}.npz') as file:
                        if variant == 'cloud':
                            end = np.sort(file['end'] @ directions, axis=1)
                            sensitivity[cohort][seed] = {}
                            for key in ('gaussian_mid', 'swapped_shape', 'restart'):
                                mask = file['swap_valid'] if key == 'swapped_shape' else slice(None)
                                alternative = np.sort(file[key][mask] @ directions, axis=1)
                                difference = np.sqrt(np.mean((end[mask] - alternative)**2, axis=(1,2)))
                                sensitivity[cohort][seed][key] = {
                                    'mean': float(difference.mean()), 'max': float(difference.max())}
                        for key, scores in record['scores'].items():
                            prediction = file['end' if key == 'end_swap_subset' else key]
                            observed = truth['clouds'][:, 1 if key == 'mid' else 2]
                            delta = np.sort(prediction @ directions, axis=1) - np.sort(observed @ directions, axis=1)
                            errors = np.sqrt(np.mean(delta**2, axis=(1,2)))
                            subset = file['swap_valid'] if key in ('swapped_shape', 'end_swap_subset') else np.ones(len(groups),bool)
                            assert subset.sum() == scores['n']
                            grouped = {g: float(errors[subset & (groups == g)].mean()) for g in np.unique(groups[subset])}
                            assert scores['groups'].keys() == grouped.keys()
                            pairs = [(v,scores['groups'][g]) for g,v in grouped.items()]
                            if pairs:
                                pairs.append((np.mean(list(grouped.values())), scores['macro']))
                                max_error = max(max_error, *(abs(a-b) for a,b in pairs))
                            checked += len(pairs)
                    for error in record['moment_check'].values():
                        assert error < 2e-6, error
    assert max_error < 2e-6, max_error
    print(json.dumps({'scores_recomputed': checked, 'max_absolute_error': max_error, 'endpoint_sensitivity': sensitivity},indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    main(parser.parse_args().folder)
