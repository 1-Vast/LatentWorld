import json
from pathlib import Path
import numpy as np
out = Path('out')
replay = Path('replay')
r = {}
for f in sorted(out.glob('winner_*.npz')):
    with np.load(f) as x, np.load(replay/f.name) as y:
        assert set(x.files)==set(y.files)
        r[f.name]=max(float(abs(x[k]-y[k]).max()) for k in x.files if x[k].dtype.kind in 'iuf')
assert len(r)==8
print(r)
(replay/'replay_audit.json').write_text(json.dumps(r,indent=2))
