"""Verify full loss equals reweighting common and clone-specific endpoint residuals."""
import json
from pathlib import Path
import numpy as np

worst_state=0.
worst_interaction=0.
scales=[]
count=0
for p in Path('artifacts').glob('*.npz'):
    d=np.load(p)
    for key,j in [('mid',1),('end',3)]:
        eligible=(d['count'][:,j:j+2]>0).all(1)
        e=d[key][eligible].astype(float)-d['truth'][eligible,j:j+2]
        n=len(e)
        b=e[:,0]-e[:,1]; c=e.mean(1)
        between=((b-b.mean(0))**2).mean()
        mean_b=np.square(b.mean(0)).mean()
        state=np.square(e).mean()
        expanded=np.square(c).mean()+.25*(between+mean_b)
        eye=~np.eye(n,dtype=bool)
        pairwise=np.square((b[:,None]-b[None])[eye]).mean()
        worst_state=max(worst_state,abs(state-expanded))
        worst_interaction=max(worst_interaction,abs(pairwise-2*n/(n-1)*between))
        scales.append((.25+.5+n/(n-1))/.25)
        count+=1
assert max(worst_state,worst_interaction)<1.e-9
Path('loss-identity.json').write_text(json.dumps({'checks':count,'state_max_error':worst_state,
    'interaction_max_error':worst_interaction,'test_objective_centered_multiplier_range':(min(scales),max(scales))},indent=2))
