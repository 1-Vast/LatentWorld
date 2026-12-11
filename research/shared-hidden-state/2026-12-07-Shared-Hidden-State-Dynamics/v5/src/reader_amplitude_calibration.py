"""Fit a convex blend on development windows and score frozen historical moments."""
import hashlib
import json
import math
from pathlib import Path
import sys


def evaluate(source):
    contents = source.read_bytes()
    rows = {(row['arm'], row['role'], row['task']): row for row in json.loads(contents)}
    results = []
    for arm in ('inherit', 'reader_b_inherit', 'reset', 'pca_rankfix', 'transfer_b2'):
        for task in ('absolute', 'disjoint_delta'):
            development = rows[arm, 'development', task]
            historical = rows[arm, 'historical_dev', task]
            baseline = historical['common_mse']
            for name in ('observed', 'predicted', 'rollout'):
                fit = development['comparison'][name]
                score = historical['comparison'][name]
                weight = min(1., max(0., fit['alignment'] / fit['energy'])) if fit['energy'] else 0.
                energy, alignment = score['energy'], score['alignment']
                assert math.isclose(baseline + energy - 2 * alignment, score['mse'], abs_tol=1e-9)
                mse = baseline + weight**2 * energy - 2 * weight * alignment
                results.append(dict(arm=arm, task=task, prediction=name, development_weight=weight,
                                    historical_mse=mse, historical_rmse=math.sqrt(mse),
                                    historical_delta_mse=mse - baseline,
                                    historical_alignment=alignment, historical_energy=energy,
                                    historical_common_mse=baseline))
    return dict(input_sha256=hashlib.sha256(contents).hexdigest(), results=results)


if __name__ == '__main__':
    source, output = map(Path, sys.argv[1:])
    output.write_bytes((json.dumps(evaluate(source), indent=2) + '\n').encode())
