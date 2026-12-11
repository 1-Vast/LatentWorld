"""Re-read original two RDS screens and independently reconstruct forecast and policy metrics."""
import json
from pathlib import Path
import numpy as np
import pyreadr
import run


def rows(d, clone, actions, primary):
    sub = d[(d.CellLine == clone) & (d.Treatment == 'Vemurafenib') &
            ((d.Dose.astype(float)-.1).abs() <= (.000001 if primary else .001))]
    obs = sub.groupby('Name').Toxicity.mean().reindex(actions).to_numpy(float)
    assert np.isfinite(obs).all()
    return obs


def verify():
    root=Path('primary')
    d=json.loads((root/'summary.json').read_text())
    raw1=pyreadr.read_r(str(run.BASE/'lcw_switch50_20261203.eNV2CA/panscreen.rds'))[None]
    raw2=pyreadr.read_r(str(run.DATA/'raw/follow.rds'))[None]
    ids, actions, x, starts, primary, follow, matched=run.load_data()
    results={'reproduced_arrays':0, 'original_menu_values':0, 'scalar_reviews':0,
             'worst_raw_error':0.,'worst_score_error':0.,'worst_marginal_mass_error':0.,
             'max_poisontest_error':0.,'affected_marginal_mean_choices':0,'conditional_state_changes':{}}
    for tag,stats in d['screens'].items():
        dest=root/tag
        primary_target=tag!='first_to_follow'
        source=follow if primary_target else primary
        atoms={}
        for path in sorted(dest.glob('*.npz')):
            left,right,name=path.stem.split('-',2);i,j=int(left),int(right)
            with np.load(path) as packed, np.load(Path('replay')/tag/path.name) as repeat:
                for k in packed.files:
                    assert np.array_equal(packed[k],repeat[k]),(tag,path,k)
                    results['reproduced_arrays']+=1
                u,w=packed['scenarios'],packed['weight']
                raw=rows(raw1 if primary_target else raw2,ids[i],actions,primary_target)
                results['original_menu_values']+=len(raw)
                results['worst_raw_error']=max(results['worst_raw_error'],max(abs(raw-packed['target'])))
                centered=u-u.mean(1,keepdims=True)
                diff=centered-(raw-raw.mean())
                bypair=np.sqrt(((centered[:,None,:]-centered[None,:,:])**2).mean(2))
                energy = float(np.dot(w, np.sqrt(np.mean(diff**2, axis=1))) - 0.5 * (w @ bypair @ w))
                a,b=run.PAIRS
                pair=(u[:,a]>u[:,b]).T@w+.5*(u[:,a]==u[:,b]).T@w
                margin_truth=(raw[a]>raw[b])+.5*(raw[a]==raw[b])
                worst=raw.max()-raw
                risk=(u.max(1)[:,None]-u>10.).T@w
                mean=u.T@w; choice=np.argmax(mean)
                tail=np.lexsort((-mean,np.round(risk,12)))[0]
                rec=[r for r in json.loads((dest/'decisions.json').read_text())['full']
                     if r['model']==name and r['origin']==ids[i]]
                partners=[z for z in matched if z!=i]
                r=rec[partners.index(j)]
                vals=[(energy,r['energy']),(np.mean((pair-margin_truth)**2),r['pair_brier']),
                      (np.mean((risk-(worst>10.))**2),r['severe_brier']),
                      (worst[choice],r['regret_mean']),(worst[tail],r['regret_tail'])]
                results['scalar_reviews']+=len(vals)
                results['worst_score_error']=max(results['worst_score_error'],max(abs(p-q) for p,q in vals))
                atoms[i,j,name]=dict(u=u,w=w,choice=int(choice),tail=int(tail),energy=energy)
        altered=0
        for i in matched:
            for j in matched:
                if i==j:continue
                self=atoms[i,j,'anchored_self']; wrong=atoms[i,j,'anchored_swap']; scramble=atoms[i,j,'scrambled']
                altered+=int(self['choice']!=wrong['choice'])
                results['affected_marginal_mean_choices']+=int(self['choice']!=scramble['choice'])
                # Check every univariate atom's mass, not only first moments.
                for a in range(run.DRUGS):
                    for val in np.unique(self['u'][:,a]):
                        dmass=abs(self['w'][self['u'][:,a]==val].sum()-scramble['w'][scramble['u'][:,a]==val].sum())
                        results['worst_marginal_mass_error']=max(results['worst_marginal_mass_error'],float(dmass))
                available=np.arange(len(ids)) if tag=='follow_to_first' else matched
                tr=np.array([n for n in available if n not in [i,j]])
                shuffled=source.copy()
                shuffled[[i,j],:,:]=412.
                specs=run.choose(x,shuffled.mean(-1),tr)
                new=run.effects(x,shuffled,tr,i,j,specs)['anchored_self']
                results['max_poisontest_error']=max(results['max_poisontest_error'],
                    float(np.max(abs(new['scenarios']-self['u']))),float(np.max(abs(new['weight']-self['w']))))
        results['conditional_state_changes'][tag]=altered
    assert results['worst_score_error']<1e-9 and results['max_poisontest_error']==0
    assert results['worst_raw_error']<1e-9 and results['worst_marginal_mass_error']<1e-9
    assert json.loads(Path('primary/summary.json').read_text())==json.loads(Path('replay/summary.json').read_text())
    Path('verification.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':verify()
