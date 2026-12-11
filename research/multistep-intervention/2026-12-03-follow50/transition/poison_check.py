from pathlib import Path
from tempfile import TemporaryDirectory
import study
from run import *
tr,va,te,_=splitdefs()['fixed']
targets=y.copy();future=np.isin(role,['test','extra'])
y[future]=np.nan
hvals=study.halves['target'].copy()
hvals[future]=np.nan
study.halves={'target':hvals}
ref=json.load(open('fixed/lock.json'))
pred=np.load('fixed/test.npz')
with TemporaryDirectory() as scratch:
    scratch=Path(scratch)
    model,conf,direct=selected(tr,va,scratch)
    lock=json.loads((scratch/'lock.json').read_text())
    assert conf==ref['config'] and lock['direct']==ref['direct']
    assert [i['accepted'] for i in ref['rounds']]==[i['accepted'] for i in lock['rounds']]
    new=model.take(te,conf,model.fit(conf))
    greatest=max(float(abs(pred[k]-new[k]).max()) for k in ['single','open'])
    maxdev=max(abs(a['score']-b['score']) for a,b in zip(ref['rounds'],lock['rounds']))
    assert greatest<1e-9 and maxdev<1e-9
savej('poison-check.json',dict(masked_held_wells=int(future.sum()),held_targets='NaN before all training and selection',changed_acceptances=0,dev_max_abs=maxdev,test_max_abs=greatest))
print(greatest,maxdev)
