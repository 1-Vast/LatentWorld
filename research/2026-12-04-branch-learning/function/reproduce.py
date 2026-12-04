"""Check independent model fits and the post-hoc calibration against their saved arrays."""
import hashlib
import json
from pathlib import Path
import numpy as np


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):
            h.update(block)
    return h.hexdigest()


def compare(first, second):
    assert {p.name for p in first.glob('*.npz')}=={p.name for p in second.glob('*.npz')}
    count=files=0; maximum=0.
    for p in sorted(first.glob('*.npz')):
        files+=1
        with np.load(p,allow_pickle=False) as a, np.load(second/p.name,allow_pickle=False) as b:
            assert set(a.files)==set(b.files)
            for key in a.files:
                x, y = a[key], b[key]; count+=1
                if x.dtype.kind in 'fc':
                    assert np.array_equal(x,y,equal_nan=True),(p.name,key)
                    valid=np.isfinite(x)
                    if valid.any():maximum=max(maximum,float(np.abs(x[valid]-y[valid]).max()))
                else:
                    assert np.array_equal(x,y),(p.name,key)
    return dict(archives=files,arrays=count,max_abs_diff=maximum)


if __name__=='__main__':
    main=compare(Path('predictions'),Path('clean'))
    second=compare(Path('repair'),Path('repair_replay'))
    assert Path('clean/scores.json').read_bytes()==Path('predictions/scores.json').read_bytes()
    assert Path('repair/repair.json').read_bytes()==Path('repair_replay/repair.json').read_bytes()
    parents=Path('/root/autodl-tmp')
    a673=parents/'lcw_stage2_amplitude50_20261204'
    chla=parents/'lcw_stage2_direction100_20261204'
    files=[chla/'panels.py', chla/'raw/chla.pkl',*sorted((chla/'raw/es').glob('*.rds')),
           a673/'data.py',a673/'secondary.py',*(a673/'raw'/n for n in ['dr_A673.rds','dr_TTC466.rds','expr_data_lab.rds']),
           *Path('.').glob('*.py'),Path('PROTOCOL.md'),Path('FOLLOWUP.md')]
    summary=dict(main=main,repair=second,score_json_identical=True,followup_json_identical=True,
                 source_sha256={str(p):digest(p) for p in files})
    Path('reproduction.json').write_text(json.dumps(summary,indent=2))
    print(main,second)

