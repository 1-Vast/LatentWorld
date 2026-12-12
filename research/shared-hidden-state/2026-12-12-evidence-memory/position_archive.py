"""Distinguish full-run sampling, exported weights and all-bag calibration."""
import json
from pathlib import Path

import numpy as np

from sources import sha,write


def audit(path):
    record=json.loads(path.read_text())
    assert sha(path.with_suffix('.pt'))==record['weights']
    n=record['training_bags']
    cfg=record['train']
    assert cfg['cap']==16 and cfg['batch']==64 and cfg['steps']==8192
    assert cfg['spatial_fraction']==-1 and cfg['accumulation_steps']==1
    every=cfg['eval_every']
    assert every*len(record['val'])==cfg['steps']
    step=(int(np.argmin(record['val']))+1)*every
    gen=np.random.default_rng(record['seed'])
    counts=np.zeros(n,int)
    for i in range(1,cfg['steps']+1):
        counts[gen.choice(n,cfg['batch'],replace=False)]+=1
        if i==step:
            selected=int(np.count_nonzero(counts))*16
    assert counts.sum()*16==record['visits'] and np.count_nonzero(counts)*16==record['unique_cells']
    return dict(regime=record['regime'],seed=record['seed'],distinct_training_slots=n*16,
                full_unique=record['unique_cells'],full_visits=record['visits'],selected_step=step,
                selected_unique=selected,selected_visits=step*64*16,minimum_val=min(record['val']),
                calibration_slots=n*16,note_sha256=sha(path),model_sha256=record['weights'])


if __name__=='__main__':
    rows=[audit(Path(f'scale_fits/{name}_{s}/representation.json')) for name in ('small','atlas')
          for s in (61,419,2053)]
    write('evidence/position_archive.json',dict(rows=rows,
          unit='array slots in the stored train split, not deduplicated biological identities',
          process='Replay sampler to first minimum validation checkpoint. All train slots enter calibration.'))
