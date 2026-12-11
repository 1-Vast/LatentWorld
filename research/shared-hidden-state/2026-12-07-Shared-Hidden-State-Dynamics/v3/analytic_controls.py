"""Check response-weighted Ridge equivalence and correlated observation errors."""
import argparse
import json
from pathlib import Path

import numpy as np


def run():
    rng = np.random.default_rng(5005)
    design, target = rng.normal(size=(82, 16)), rng.normal(size=(82, 16))
    reader = rng.normal(size=(16, 4))
    metric = np.eye(16) + reader @ reader.T
    gram = design.T @ design
    cross = design.T @ target
    penalty = 100.
    identity = np.eye(16)
    baseline = np.linalg.solve(gram + penalty * identity, cross)
    weighted_coeff = np.linalg.solve(np.kron(metric, gram + penalty * identity),
                                     (cross @ metric).reshape(-1, order='F')).reshape(16, 16, order='F')
    isotropic = np.linalg.solve(np.kron(metric, gram) + penalty * np.eye(256),
                                (cross @ metric).reshape(-1, order='F')).reshape(16, 16, order='F')
    eigenvalues, vectors = np.linalg.eigh(metric)
    spectral = np.column_stack([np.linalg.solve(gram + penalty / m * identity, q)
                                for m, q in zip(eigenvalues, (cross @ vectors).T)]) @ vectors.T
    np.testing.assert_allclose(weighted_coeff, baseline, atol=1e-12)
    np.testing.assert_allclose(isotropic, spectral, atol=1e-12)

    def update_error(p, r, c, gain):
        return (1-gain)**2*p + gain**2*r + 2*gain*(1-gain)*c

    p, r, c = 1., 4., 1.4
    optimal = (p-c)/(p+r-2*c)
    return dict(weighted_equal_penalty_max_delta=float(np.max(np.abs(weighted_coeff-baseline))),
                isotropic_equals_spectral_max_delta=float(np.max(np.abs(isotropic-spectral))),
                correlated_update=dict(prior_mse=p, observation_mse=r, covariance=c,
                    assumed_independent_gain=p/(p+r), assumed_independent_mse=update_error(p,r,c,p/(p+r)),
                    true_gain=optimal, true_mse=update_error(p,r,c,optimal)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    options = parser.parse_args()
    options.out.write_text(json.dumps(run(), indent=2)+'\n')
