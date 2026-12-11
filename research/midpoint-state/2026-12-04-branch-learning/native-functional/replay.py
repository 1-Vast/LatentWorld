from pathlib import Path
import json
import sys
import numpy as np
import torch

root=Path.cwd()
checks={}
for tag in ('CHLA9','A673'):
    with np.load(root/'out'/(tag+'.npz')) as a,np.load(root/'repeat'/(tag+'.npz')) as b:
        assert set(a.files)==set(b.files)
        for k in a.files:
            np.testing.assert_array_equal(a[k],b[k])
        choices={}
        for s in ('341','342'):
            calls=a['branch_open_'+s].argmax(1)
            choices[s]={m:int((calls!=a[m+'_'+s].argmax(1)).sum())
                       for m in ('branch_skip','branch_swap','direct_open','endpoint_open')}
        ar=len(a.files)
    weights=list((root/'repeat/weights').glob(tag+'_*.pt'))
    for w in weights:
        first=torch.load(root/'out/weights'/w.name,map_location='cpu', weights_only=False)
        rep=torch.load(w,map_location='cpu',weights_only=False)
        assert first['weights'].keys()==rep['weights'].keys()
        for k in first['weights']:
            torch.testing.assert_close(first['weights'][k],rep['weights'][k],rtol=0,atol=0)
        for k in ('train','test','phases'):
            np.testing.assert_array_equal(first[k],rep[k])
        for k in first['aux']:
            if first['aux'][k] is not None:
                np.testing.assert_array_equal(first['aux'][k],rep['aux'][k])
    fp=root/'out'/(tag+'-fit.json')
    train=json.loads(fp.read_text())
    assert len(weights)==train['folds']*6
    checks[tag]=dict(arrays=ar,weight_files=len(weights),max_abs_difference=0,
        changed_first_action_from_branch=choices)
    print(tag,checks[tag],flush=True)
(root/'replay.json').write_text(json.dumps(checks,indent=2))
