"""Reconstruct independent labels for both production experiments and replay the received operator bounds."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
RESEARCH=HERE.parents[1]


def main():
    motif=json.loads((HERE/'motif-results.json').read_text())['scores']
    path=RESEARCH/'2026-12-02-staged-world/pretrain/data/dynavelo_motif.npz'
    with np.load(path) as d,np.load(HERE/'motif-predictions.npz') as p:
        raw=d['a'];train=d['split']=='train';test=d['split']=='test'
        target=(raw[test]-raw[train].mean(0))/np.maximum(.1,raw[train].std(0))
        np.testing.assert_allclose(target,p['observed'])
        for k,score in motif.items():
            np.testing.assert_allclose(np.linalg.norm(target-p[k])/np.sqrt(target.size),score,rtol=2e-6)
    folder=RESEARCH/'2026-12-02-unpaired-training'
    new=json.loads((HERE/'unpaired-results.json').read_text())
    old=json.loads((folder/'scores.json').read_text())
    with np.load(folder/'fly.npz') as d,np.load(HERE/'unpaired-predictions.npz') as p,np.load(folder/'predictions.npz') as prior:
        assert new['paths']==old['paths'] and new['libraries']==old['groups']
        truth=np.stack([[d['x'][(d['lib']==g)&(d['age']==d['ages'][end])].mean(0)
                         for _,end in old['paths']] for g in old['groups']])
        np.testing.assert_array_equal(truth,p['truth'])
        early=d['a'].mean(1)
        prototypes=(early-d['a'].mean((0,1)))/np.maximum(.05,d['a'].std((0,1)))
        np.testing.assert_allclose(prototypes,p['prototypes'])
        for arm,s in new['arms'].items():
            np.testing.assert_allclose(np.sqrt(np.mean((p[arm]-truth)**2,axis=-1)),s['future_by_library_path'])
            projected=p[arm+'_aux']
            dist=np.linalg.norm(projected[:,None]-prototypes[None],axis=-1)
            np.testing.assert_array_equal(dist.argmin(1),s['stage_predictions'])
            assert (dist.argmin(1)==p['window_ids']).sum()==s['correct_window']
            np.testing.assert_allclose(np.sqrt(np.mean((projected-prototypes[p['window_ids']])**2)),s['auxiliary_rmse'])
        old_errors=[]
        for rec in old['scores']:
            pred=prior['pred_{}_{}'.format(rec['seed'],rec['arm'])]
            old_errors.extend((np.sqrt(np.mean((truth-pred)**2,axis=-1))-rec['rmse']).ravel())
        assert max(np.abs(old_errors))<1e-12
    LP=json.loads((folder/'operator_bounds.json').read_text())
    with np.load(folder/'operators.npz') as f:
        for rec in LP:
            t='{seed}_{arm}_{group}_'.format(**rec)
            h,q,op=(f[t+v] for v in ('h','q','original'))
            for key in ('hi','lo'):
                mat=f[t+key]
                np.testing.assert_allclose(h@mat,h@op,atol=1e-8)
                assert (mat>=-1e-8).all() and np.max(abs(mat.sum(1)-1))<1e-7
            np.testing.assert_allclose((q@(f[t+'hi']-f[t+'lo']))[rec['component']],rec['width'],atol=1e-8)
    print(f'{len(motif)} motif predictions, {6*len(new["arms"])} new future scores, '
          f'{len(old_errors)} received scores and {len(LP)} feasible operator intervals verified.')


if __name__=='__main__':
    main()
