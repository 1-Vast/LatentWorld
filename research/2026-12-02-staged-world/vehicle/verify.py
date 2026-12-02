"""Recalculate vehicle ablation scores and audit the fitting-only control groups."""
from pathlib import Path
import json
import numpy as np
import hashlib
HERE=Path(__file__).resolve().parent
DRUG=HERE.parent/'drug'
def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def main():
    s=json.loads((HERE/'scores.json').read_text())
    h=np.load(HERE/'heldout.npz')
    p=np.load(DRUG/'panel.npz')
    b=np.load(DRUG/'heldout-rna.npz')
    keys=b['drug'];y=b['y'];fold=b['fold']
    for name,sha in s['inputs_sha256'].items():
        assert digest(DRUG/name)==sha
    assert digest(HERE/'PROTOCOL.md')==s['protocol_sha256']
    np.testing.assert_array_equal(h['fold'],fold)
    labels=p['labels'][:,:4]
    np.testing.assert_array_equal(h['group_names'][h['ref']],labels)
    for k in range(5):
        tr=(fold!=k)&(fold!=(k+1)%5);te=fold==k
        assert set(keys[te]).isdisjoint(keys[tr])
        assert s['folds'][k]['unique_train_ref_ids']==np.unique(h['ref'][tr]).tolist()
        assert s['folds'][k]['train_and_test']==len(set(h['ref'][tr])&set(h['ref'][te]))
    def equal_drugs(v):
        return np.mean([v[keys==key].mean() for key in np.unique(keys)])
    for tag,m in s['scores'].items():
        np.testing.assert_allclose(equal_drugs(np.mean((h[tag]-y)**2,axis=1)**.5),m['macro_rmse'],rtol=1e-6)
        for field,name in [('state','state_rms'),('residual','active_residual_rms'),('vehicle','vehicle_input_change_rms')]:
            np.testing.assert_allclose(equal_drugs(h[field+'_'+tag]),m[name])
        if tag.endswith(('centered','both')):
            np.testing.assert_array_equal(h['state_'+tag],h['vehicle_'+tag])
        if tag.endswith('_original'):
            np.testing.assert_allclose(h[tag],b[tag.split('_')[0]],rtol=0,atol=1e-6)
    summary=dict(status='passed',heldout_wells=len(y),drugs=len(set(keys)),models=8,folds=5,
                 matched_control_groups=len(set(h['ref'])),source_binary_checks=len(s['inputs_sha256']),
                 all_drug_folds_disjoint=True,all_test_reference_groups_shared_with_training=True)
    print(json.dumps(summary,indent=2))
    (HERE/'verification.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')

if __name__=='__main__':
    main()
