"""Pin existing biological panels and the exact parent. Never fetch external data."""
import hashlib
import json
import platform
from pathlib import Path

import numpy as np

HOME = Path('/root/autodl-tmp')
PRIOR = HOME / 'lcw_second_dynamics.iSPvq3sb'
LOCK = HOME / 'lcw_transport_schedule.IkdvGUPf' / 'locked'
BLOOD = ('GSE56931', 'GSE48113', 'GSE39445', 'GSE113883')
TRAIN = ('Cuomo', 'Jerber')
EXTERNAL = ('Strober', 'CD4', 'Hypoxia') + BLOOD
INPUTS = {s: PRIOR / (s + '-bags.npz') for s in TRAIN}
INPUTS.update(Strober=LOCK / 'heart.npz', CD4=LOCK / 'tcell.npz', Hypoxia=PRIOR / 'heart-source.npz')
INPUTS.update({s: PRIOR / 'periodic' / (s+'-panel.npz') for s in BLOOD})
GEOMETRY = HOME / 'lcw_rollout_supervision_20261211/runs/static_atlas/geometry.npz'
EDGES = HOME / 'lcw_corpora_20261204/large/temporal/edges.npz'


def sha(path):
    with open(path, 'rb') as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(2**20), b''):
            h.update(block)
    return h.hexdigest()


def write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def audit():
    import scipy
    import torch

    prior = PRIOR / 'experiment.py'
    assert sha(prior) == 'a9cc8232c426b039385b9d118562b31e3d7202c2378fa7e5e55344f9de3ff8a7'
    paths = [prior, EDGES, GEOMETRY, *INPUTS.values()]
    Path('evidence/inputs.sha256').write_text(''.join(f'{sha(p)}  {p}\n' for p in paths))
    receipt = {}
    for study, path in INPUTS.items():
        with np.load(path, allow_pickle=False) as z:
            k = next(k for k in ('data', 'mean', 'x') if k in z)
            assert len(set(z['genes'])) == len(z['genes'])
            receipt[study] = dict(shape=z[k].shape, genes=len(z['genes']),
                                  gene_digest=hashlib.sha256(z['genes'].tobytes()).hexdigest(),
                                  labels=sorted(z.files))
    write('evidence/assets.json', receipt)
    write('evidence/environment.json', dict(python=platform.python_version(), numpy=np.__version__,
          scipy=scipy.__version__, torch=torch.__version__, cuda=torch.version.cuda,
          device=torch.cuda.get_device_name(), platform=platform.platform()))
    with np.load(INPUTS['Cuomo']) as f:
        xx = f['mean'][:8, :, 0]
    x = torch.tensor(xx, dtype=torch.float64, device='cuda', requires_grad=True)
    loss = ((x - x.mean(0)) ** 2).mean()
    loss.backward()
    np.testing.assert_allclose(loss.item(), xx.var(0).mean(), atol=1e-12)
    assert x.grad.isfinite().all()
    write('evidence/smoke.json', dict(shape=x.shape, variance=loss.item(), gradient=x.grad.norm().item()))


if __name__ == '__main__':
    audit()
