"""Verify public research calls against saved forecasts on every held-out window."""
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

from state_interface import IntervalFilter, estimate

base = Path(__file__).resolve().parent
archive = np.load(sys.argv[1])
out = {}
for cohort in ('Cuomo','Jerber'):
    checkpoint = base/'out'/(cohort+'_16.npz')
    model = IntervalFilter(checkpoint, archive['feature_names'])
    with np.load(checkpoint) as fit:
        genes = fit['genes'][:32]
        rows = fit['test_rows']
        expected = fit['test/filter']
        expected_open = fit['test/open']
    source = archive['source_x'][:,:,genes]
    valid, times, hours = (archive[k] for k in ('source_valid','source_time_hours','elapsed_hours'))
    ids, traj = archive['source_id'], archive['trajectory_id']
    err=[]; open_error=[]; order=[]
    for (i,j), ref, ref_open in zip(rows,expected,expected_open):
        init = estimate(source[i][valid[i]],model.genes,traj[i],times[i])
        assert model.predict(init,0) is init
        prior = model.predict(init, hours[i])
        assert prior.time_hours == times[j] and traj[j]==traj[i]
        current = source[j][valid[j]]
        seed = int.from_bytes(hashlib.sha256(ids[j].encode()).digest()[:8], 'big')
        sel = np.random.default_rng(seed).permutation(len(current))[:min(16,len(current)//2)]
        measured = estimate(current[sel],model.genes,traj[j],times[j])
        posterior = model.update(prior,measured)
        final = model.predict(posterior,hours[j])
        err.append(abs(final.values-ref).max())
        open_error.append(abs(model.predict(prior,hours[j]).values-ref_open).max())
        order.append(np.min(np.diff(final.values.reshape(-1,5),axis=1)))
    for bad in (replace(measured,population='other'),replace(measured,time_hours=measured.time_hours+1),replace(measured,genes=tuple(reversed(measured.genes)))):
        try:
            model.update(prior,bad)
        except ValueError:
            continue
        raise AssertionError("A mismatched observation was accepted.")
    out[cohort]=dict(windows=len(rows),max_updated=float(max(err)),max_open=float(max(open_error)),
                     minimum_adjacent_quantile_gap=float(min(order)), mismatches_rejected=3)
    assert max(err+open_error)<1e-10 and min(order)>=0
(base/'interface_check.json').write_text(json.dumps(out,indent=2))
print(out)
