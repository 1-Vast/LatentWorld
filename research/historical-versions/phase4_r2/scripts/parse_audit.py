import json, pathlib
from collections import Counter
import h5py
import numpy as np
from audit_data import column, matrix_header
from observation_data import digest

root = pathlib.Path(__file__).resolve().parents[1]
source = root.parents[1] / 'datatset/Human Cytokine Dictionary/Parse_100K_PBMC_cytokines.h5ad'
with h5py.File(source) as f:
    obs = f['obs']
    donor, sample, treatment, condition = (column(obs[key]) for key in ('donor','sample','treatment','cytokine'))
    counts = Counter(zip(donor, sample, treatment, condition))
    features = column(f['var/_index'])
    assert len(set(features)) == len(features)
    assert all(len(set(treatment[donor == d])) == 2 and len(set(sample[donor == d])) == 2 for d in set(donor))
    matrix = matrix_header(f['X'])
    assert all(np.isfinite(f['X/data'][i:i+1_000_000]).all() for i in range(0,len(f['X/data']),1_000_000))
folds = [sorted(set(donor),key=lambda label:int(label.removeprefix('Donor')))[i::4] for i in range(4)]
result = {'data_sha256':digest(source),'matrix':matrix,'unique_features':len(features),
          'source_semantics':'contemporaneous PBS reference', 'endpoint_semantics':'observed published condition',
          'sample_counts':[dict(donor=d,sample=s,treatment=t,condition=c,cells=n) for (d,s,t,c),n in sorted(counts.items())],
          'folds':[dict(test_donors=test, train_donors=sorted(set(donor)-set(test))) for test in folds]}
(root/'manifests/parse_100k_audit.json').write_text(json.dumps(result,indent=2)+'\n')

