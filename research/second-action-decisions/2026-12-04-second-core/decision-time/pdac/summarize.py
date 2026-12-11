import json
from pathlib import Path

import numpy as np

r=json.loads(Path('results.json').read_text()); ver=json.loads(Path('verification.json').read_text());s={}
rng=np.random.default_rng(48792)
for k,v in r.items():
    comp=v['scopes']['complete']; cohorts={}; paired={}
    for mode,b in comp.items():
        cohorts[mode]={name:b[name] for name in ['regret','hit','score']}
    for name,other in [('rank1','common'),('rank1','direct'),('rank1','rank1_swap'),('direct','common'),('direct','direct_swap')]:
        patients=sorted(comp[name]['by_patient'])
        def extract(m,p):
            return np.array([z['regret'] for z in comp[m]['by_patient'][p]])
        d=[extract(name,p)-extract(other,p) for p in patients]
        ds=np.array([a.mean() for a in d]); boot=np.mean(rng.choice(ds,size=(50000,len(ds)),replace=True),axis=1)
        values=np.concatenate(d)
        paired[name+' minus '+other]=dict(delta=ds.mean(),ci=np.quantile(boot,[.025,.975]).tolist(),patient_wtl=[int(np.sum(ds< -1e-10)),int(np.sum(abs(ds)<=1e-10)),int(np.sum(ds>1e-10))],menu_wtl=[int(np.sum(values< -1e-10)),int(np.sum(abs(values)<=1e-10)),int(np.sum(values>1e-10))])
    s[k]=dict(complete=cohorts,available={n:a['regret'] for n,a in v['scopes']['available'].items()},opportunity=v['opportunity'],paired=paired,extra=ver[k]['extra_baselines'])
Path('summary.json').write_text(json.dumps(s,indent=2))
for k in s:
    selected='direct minus common' if k=='SBliss_probes' else 'rank1 minus common'
    print(k, s[k]['paired'][selected])

