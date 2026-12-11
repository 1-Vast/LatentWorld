from pathlib import Path
import json
import numpy as np

here=Path(__file__).resolve().parent
with np.load(here/'predictions.npz') as p:
    r=json.loads((here/'summary.json').read_text())
    by={k:float(abs(np.sqrt(((p[k]-p['truth'])**2).mean(axis=1)).mean()-v)) for k,v in r['average'].items()}
    print(by)
    assert max(by.values())<1e-12
    (here/'replay.json').write_text(json.dumps(by,indent=2))
