"""Recompute culture-level diagnostics from frozen endpoint forecasts."""
import json
from pathlib import Path
import sys

import numpy as np


def main(root):
    result = {}
    for cohort in ('Cuomo', 'Jerber'):
        scores = {}
        result[cohort] = scores
        with np.load(root/cohort/'update_predictions.npz') as a:
            target = np.sort(a['target'] @ a['dirs'],axis=1)
            for seed in (609,812,1403):
                rows = {}
                scores[str(seed)] = rows
                for group in np.unique(a['groups']):
                    ids = a['groups']==group
                    errors = {}
                    for gain in ('0.0','0.25','0.5','0.75','1.0','restart'):
                        q = np.sort(a[f'{seed}_{gain}'][ids] @ a['dirs'],axis=1)
                        residual = q-target[ids]
                        common = residual.mean(0)
                        common_mse = np.square(common).mean()
                        centered_mse = np.square(residual-common).mean()
                        total = np.square(residual).mean()
                        assert abs(total-common_mse-centered_mse) < 1e-12
                        errors[gain] = {'common':float(common_mse),'centered':float(centered_mse),
                                        'rmse':float(np.sqrt(np.square(residual).mean((1,2))).mean())}
                    rows[group] = errors
    print(json.dumps(result,indent=2))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
