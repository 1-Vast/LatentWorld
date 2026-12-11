"""Post-lock comparison of the same four observed drugs across all patient swaps."""
import itertools
import json
from pathlib import Path

import numpy as np

import pdxo
from run import LAM, eligible, loss, make_base, readouts, sensors, split_inner


d = pdxo.load(None)
y = d['y']
z = np.load('locked/pdxo-forecast.npz')
results = []
all_predictions = {}
for j, (all_train, test) in enumerate(d['folds']):
    prefix = f'{j}/'
    p, q = z[prefix+'pool'], z[prefix+'menu']
    fit, dev = split_inner(all_train, d['ids'])
    fit, dev, train, test = [eligible(d, i, p, q) for i in (fit, dev, all_train, test)]
    selected = sensors(y[fit][:,p], y[fit][:,q], d['stage'][fit])[0]['variance'][:4]
    actions = np.r_[p, q]
    bv, bt = make_base(d, fit, dev, actions), make_base(d, train, test, actions)
    err = [loss(readouts(bv, y[fit][:,p], y[dev][:,p], selected, 'assimilated', v), y[dev][:,q]).mean(0) for v in LAM]
    lam = LAM[min(range(len(LAM)), key=lambda i:(err[i][0], err[i][4]))]
    true = y[test][:,q]
    own = readouts(bt, y[train][:,p], y[test][:,p], selected, 'assimilated', lam)
    assert np.allclose(own, z[prefix+'variance-4-assimilated-0'], rtol=0, atol=1e-11)
    donors = [a for a in itertools.permutations(range(len(test))) if all(i != k for i, k in enumerate(a))]
    swaps = [readouts(bt, y[train][:,p], y[test[list(a)]][:,p], selected, 'assimilated', lam) for a in donors]
    bad = np.mean([loss(s,true) for s in swaps], axis=0)
    good = loss(own,true)
    common = loss(bt['b'][:,len(p):],true)
    results.append(np.stack([good,bad,common]))
    all_predictions[prefix+'own'] = own
    all_predictions[prefix+'other'] = np.stack(swaps)
    all_predictions[prefix+'probe_ids'] = p[selected]
v=np.concatenate(results,axis=1)
rng=np.random.default_rng(103)
b=rng.integers(v.shape[1],size=(4000,v.shape[1]))
out={'methods':['self','mean_all_derangements','common'],'measures':['regret','top3_regret','top1_hit','top3_hit','MSE'],'mean':v.mean(1).tolist(),'interval_self_minus_swapped_regret':np.quantile((v[0,:,0]-v[1,:,0])[b].mean(1),[.025,.975]).tolist(),'interval_self_minus_common_regret':np.quantile((v[0,:,0]-v[2,:,0])[b].mean(1),[.025,.975]).tolist(),'counts_self_beats_equals_loses_common':[(v[0,:,0]<v[2,:,0]-1e-9).sum().item(),(abs(v[0,:,0]-v[2,:,0])<1e-9).sum().item(),(v[0,:,0]>v[2,:,0]+1e-9).sum().item()]}
np.savez_compressed('pdxo-variance-audit.npz', **all_predictions)
Path('pdxo-variance-audit.json').write_text(json.dumps(out,indent=2))
