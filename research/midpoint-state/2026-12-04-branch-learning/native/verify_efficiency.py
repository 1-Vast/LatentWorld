"""Check test isolation, nested subsets and all 120 new model checkpoints."""
import json
from pathlib import Path
import os
import numpy as np
import torch
from experiment import ARMS, CONFIG, LatentWorld, prep, state, duplicate, step, read


@torch.no_grad()
def main():
    root=Path.cwd()
    orig=np.load(root/'cells.npz')
    eff=json.loads((root/'efficiency.json').read_text())
    checks=[]; score_differences=[]
    for fold in range(5):
        test0=np.flatnonzero(orig['fold']==fold)
        prev=set()
        for fraction in (.25,.5):
            path=root/'efficiency'/str(fraction)/f'fold-{fold}'
            os.chdir(path)
            try:
                d,xs,mu,sigma=prep(fold)
                tr=set(d['ids'][d['fold']!=fold].tolist())
                assert prev<=tr
                prev=tr
                ix=np.flatnonzero(d['fold']==fold)
                assert np.array_equal(d['ids'][ix],orig['ids'][test0])
                assert np.array_equal(d['target'][ix],orig['target'][test0])
                assert set(d['ids'][ix]).isdisjoint(tr)
                baseline=LatentWorld(CONFIG).cuda().eval()
                for seed in (71,103):
                    for name,(_,_,direct) in ARMS.items():
                        tag=f'{fold}-{seed}-{name}'
                        baseline.load_state_dict(torch.load(path/'artifacts'/(tag+'.pt'),weights_only=True))
                        z=duplicate(state(baseline,xs[0],ix))
                        middle=step(baseline,z,1,48.)
                        late=step(baseline,z,1,96.) if direct else step(baseline,middle,2,48.)
                        y=read(baseline,late,mu,sigma).cpu().numpy()
                        old=np.load(path/'artifacts'/(tag+'.npz'))['end']
                        checks.append(float(abs(y-old).max()))
            finally:
                os.chdir(root)
    assert len(checks)==120 and max(checks)<1e-5
    # Recompute mean branch and equal-clone interaction errors by explicit unordered pairs.
    for fraction in (.25,.5):
        branch={k:[] for k in ARMS}; inter={k:[] for k in ARMS}
        for fold in range(5):
            oids=np.flatnonzero((orig['fold']==fold)&(orig['count'][:,3:5]>0).all(1))
            for seed in (71,103):
                for k in ARMS:
                    a=np.load(root/'efficiency'/str(fraction)/f'fold-{fold}'/'artifacts'/f'{fold}-{seed}-{k}.npz')
                    j=np.flatnonzero((a['count'][:,3:5]>0).all(1))
                    assert np.array_equal(a['clone'][j],orig['ids'][oids])
                    estimated=a['end'][j,0]-a['end'][j,1]
                    target=orig['target'][oids,3]-orig['target'][oids,4]
                    err=estimated-target
                    branch[k].extend(np.linalg.norm(err,axis=1)/np.sqrt(err.shape[1]))
                    rows=[]
                    for i in range(len(j)):
                        others=np.delete(err,i,axis=0)
                        rows.append(np.mean(np.linalg.norm(err[i]-others,axis=1))/np.sqrt(err.shape[1]))
                    inter[k].extend(rows)
        for metric,values in [('branch',branch),('interaction',inter)]:
            for k in ARMS:
                score_differences.append(abs(np.mean(values[k])-eff[str(fraction)]['scores'][k+'/'+metric]))
    assert max(score_differences)<1e-7
    out={'new_checkpoints':len(checks),'max_abs_prediction_difference':max(checks),
         'new_macro_scores':len(score_differences),'max_abs_macro_score_difference':max(score_differences),
         'matching_test_outcomes_and_nested_disjoint_training':True}
    (root/'efficiency-verification.json').write_text(json.dumps(out,indent=2))
    print(json.dumps(out))


if __name__=='__main__':
    main()
