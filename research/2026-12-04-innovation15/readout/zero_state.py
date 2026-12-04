"""Audit the RBF intercept on frozen folds, keeping each selected gain unchanged."""
from pathlib import Path
import json
import numpy as np

from edge_readout import menu,projections
from verify import avg,output


def run(tag):
    root=Path('results')
    with np.load(root/(tag+'.npz')) as f:
        arrays=dict(f)
    scores=json.loads((root/(tag+'-scores.json')).read_text())
    rows=arrays['row'];ids=arrays['ids'];stages=arrays['stage'];y=arrays['truth']
    base=arrays['common']
    pre=arrays['R15_unit']-base
    neutral=np.empty_like(pre); gain=np.empty((len(rows),1))
    for fi in np.unique(arrays['fold']):
        pos=arrays['fold']==fi
        with np.load(root/f'{tag}-{fi}.npz') as f:
            z,cross,i,j=f['delta'],f['delta_cross'],*f['pair_index']; ss=f['stage_train']
            u=f['utility']; a,b=np.triu_indices(u.shape[1],1)
            d=u[:,a]-u[:,b]; dy=d[i]-d[j]
            weights=f['pair_weights']/np.array([np.sum(ss[i]==t) for t in ss[i]])[:,None]
            def resolve(q):
                pr=.5*(projections(z,q,i,j,ss,True)+projections(cross,q,i,j,ss,True))
                return menu(pr@(weights*dy)/weights.sum(0),a,b,base[pos],True)
            np.testing.assert_allclose(resolve(f['delta_query']),pre[pos],atol=1.e-10,rtol=0)
            neutral[pos]=resolve(np.zeros_like(f['delta_query']))
            gain[pos]=scores['fold_selection'][str(fi)]['rule']['R15'][1]
    sw=np.arange(len(y)).reshape(-1,2)[:,::-1].ravel()
    pred={'common':base, 'original_unit':base+pre,'original_unit_swap':base+pre[sw],
          'zero_anchored_unit':base+pre-neutral,'zero_anchored_unit_swap':base+pre[sw]-neutral,
          'intercept_only_unit':base+neutral,'zero_anchored_selected':base+gain*(pre-neutral),
          'zero_anchored_selected_swap':base+gain*(pre[sw]-neutral),'intercept_only_selected':base+gain*neutral}
    out={}
    a,b=np.triu_indices(y.shape[1],1)
    for k,p in pred.items():
        c=y.max(1)-(output(p)*y).sum(1)
        delta=(p[:,a]-p[:,b])-(y[:,a]-y[:,b])
        e=((delta[::2]-delta[1::2])**2).mean(1)
        out[k]={'regret':float(avg(c,ids,stages)),'interaction':float(np.sqrt(avg(np.repeat(e,2),ids,stages))),
                'choice_changes_from_common':int((output(p)!=output(base)).any(1).sum())}
    np.savez_compressed('zero-'+tag+'.npz',neutral=neutral,**pred)
    return {'scores':out,'max_centered_state_contribution':float(abs(pre-neutral).max()),
            'own_vs_swapped_unit_choices':int((output(pred['zero_anchored_unit'])!=output(pred['zero_anchored_unit_swap'])).any(1).sum())}


if __name__=='__main__':
    v={k:run(k) for k in ('CHLA9','A673','Busch')}
    Path('zero-state.json').write_text(json.dumps(v,indent=2)+'\n')
