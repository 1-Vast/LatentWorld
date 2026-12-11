"""Audit a frozen two-step interval predictor using the same second-step weights."""
import json
import sys
from pathlib import Path
import numpy as np

archive, out = sys.argv[1], Path(sys.argv[2])
a = np.load(archive)
preds = np.load(out / 'predictions.npz')
weights = np.load(out / 'weights.npz')
scores = json.loads((out / 'summary.json').read_text())
genes, levels, pairs = (preds[k] for k in ('genes', 'levels', 'pairs'))
def quant(side):
    return np.stack([np.quantile(v[m][:, genes], levels, axis=0).T.flatten() for v,m in zip(a[side+'_x'], a[side+'_valid'])])
x, y = quant('source'), quant('target')
t, h = a['source_time_hours']/24, a['elapsed_hours']/24
study, group, role = a['background_id'], a['group_id'], a['split']
report = {}
outputs = {}
for cohort in sorted(set(study)):
    alpha = scores[cohort+'/joint/open']['alpha']
    name = f'{cohort}_joint_open_test_{alpha}'
    coef, mean, scale = (weights[name+'_'+k] for k in ('coef','mean','scale'))
    i, j = pairs[(study[pairs[:,0]]==cohort)&(role[pairs[:,0]]=='test')].T
    def step(z, ids):
        f = np.c_[np.ones(len(z)), np.log1p(t[ids]), np.log1p(h[ids]), (z-mean)/scale/np.sqrt(z.shape[1])]
        return np.sort((z+f@coef).reshape(len(z),len(genes),len(levels)),axis=-1).reshape(z.shape)
    mid = step(x[i], i)
    delta = mid-x[i]
    ref = np.stack([(y-x)[(role=='train')&(study==cohort)&(t==t[row])&(h==h[row])].mean(0) for row in i])
    variants={'own':mid,'common_update':x[i]+ref,'measured_restart':x[j]}
    for method, states in variants.items():
        p = step(states,j)
        if method=='own': np.testing.assert_allclose(p,preds[name])
        e = np.sqrt(((p-y[j])**2).mean(1))
        outputs[cohort+method]=p
        report[cohort+'/'+method]=float(np.mean([e[group[i]==v].mean() for v in set(group[i])]))
    errors=[]
    for k,row in enumerate(i):
        donors=np.flatnonzero((t[i]==t[row])&(h[i]==h[row])&(group[i]!=group[row]))
        repeated=np.full(len(donors),j[k]);p=step(x[row]+delta[donors],repeated)
        outputs[f'{cohort}_swap_{k}']=p
        errors.append(np.sqrt(((p-y[j[k]])**2).mean(1)).mean())
    report[cohort+'/swap']=float(np.mean([np.array(errors)[group[i]==v].mean() for v in set(group[i])]))
np.savez_compressed(out/'audit_predictions.npz',**outputs)
(out/'audit.json').write_text(json.dumps(report,indent=2));print(report)
