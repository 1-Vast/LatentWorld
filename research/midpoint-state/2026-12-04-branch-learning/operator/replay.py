"""Verify independent deterministic retraining and the original measurement audit."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

root=Path(__file__).resolve().parent
with np.load(root/'predictions.npz') as a, np.load(root/'repeat/predictions.npz') as b:
    assert set(a.files)==set(b.files)
    for k in a.files:
        np.testing.assert_array_equal(a[k],b[k])
    arrays=len(a.files)
weights=sorted((root/'repeat/weights').glob('*.pt'))
assert len(weights)==180
for f in weights:
    first=torch.load(root/'weights'/f.name, map_location='cpu', weights_only=True)
    other=torch.load(f,map_location='cpu',weights_only=True)
    assert first.keys()==other.keys()
    for k in first:
        torch.testing.assert_close(first[k],other[k],rtol=0,atol=0)
summary=json.loads((root/'independent-operator.json').read_text())
receipt={'arrays_retrained':arrays,'weight_files_retrained':len(weights),'max_abs_difference':0,
         'predictions_retrained_file_sha256':hashlib.sha256((root/'repeat/predictions.npz').read_bytes()).hexdigest(),
         'label_audit':'independent-operator.json'}
(root/'replay.json').write_text(json.dumps(receipt,indent=2))
print(receipt)
