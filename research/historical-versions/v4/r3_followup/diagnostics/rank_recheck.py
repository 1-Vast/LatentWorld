"""Compare the original and patched rank checks on fixed abstract matrices."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
WORKER = """
import json
import numpy as np
from lcw_mechanism.world.identifiability import residual_rank_certificate as certify

time = np.arange(4., dtype=float)
fields = ('nuisance_rank', 'residual_rank', 'residual_singular_values', 'absolute_cutoff')
result = {}
for scale in (1., 1e-10, 1e10):
    nuisance = np.column_stack((np.ones(4), scale * time))
    certificate = certify((1 + time)[:, None], nuisance)
    result[str(scale)] = {key: certificate[key] for key in fields}

mechanism = np.vstack([i * np.eye(2) for i in range(1, 5)])
nuisance = np.tile(np.eye(2), (4, 1))
projection = np.kron(np.eye(4), np.array([[1., 0.]]))
result['latent_rank'] = certify(mechanism, nuisance)['residual_rank']
result['observed_rank'] = certify(projection @ mechanism, projection @ nuisance)['residual_rank']
print(json.dumps(result))
"""


if __name__ == '__main__':
    result = {}
    for version, parent in [('original', ROOT), ('candidate', ROOT / 'candidate')]:
        source = parent / 'LatentCellWorld_src_R3' / 'src'
        proc = subprocess.check_output([sys.executable, '-B', '-c', WORKER],
                                       env={**os.environ, 'PYTHONPATH': str(source)})
        result[version] = json.loads(proc)
    scales = ('1.0', '1e-10', '10000000000.0')
    assert [result['original'][key]['residual_rank'] for key in scales] == [0, 1, 1]
    assert [result['candidate'][key]['residual_rank'] for key in scales] == [0, 0, 0]
    assert [result['candidate'][key]['nuisance_rank'] for key in scales] == [2, 2, 2]
    assert (result['candidate']['latent_rank'], result['candidate']['observed_rank']) == (2, 1)
    print(json.dumps(result, indent=2, allow_nan=False))
