"""Fit count, confluence and schedule comparators with frozen input roles."""
from pathlib import Path
import sys

import numpy as np

from gram_controls import exposure_mean,reassign,ridge,scheduled_mean
from gram_fit import METHODS,predict,profile,train
from gram_inputs import SEEDS,exposure,load,subset,u2os,waiting
from sources import write

OUT=Path('studies/gram')
FITS=Path('gram_fits')


def fit_suite(tag,d,test,reverse=False):
    z,penalties=ridge(d,test,reverse)
    avg=exposure_mean if reverse else scheduled_mean
    z['common']=avg(d,test)
    z['zero']=np.zeros_like(z['common'])
    log,elapsed,profiles=[],[],[]
    each={}
    def save(key,x):
        each.setdefault(key,[]).append(x)
    for seed in SEEDS:
        if reverse:
            source=waiting(load('onset'),(1,))
            anchor,snorm,summary=train(source,'gram',seed,FITS/f'anchor_{seed}.pt')
            elapsed.append(summary.pop('seconds'))
            log.append(dict(source='anchor',**summary))
            ref=profile(anchor,snorm,source)[0]
            assert ref['energy']>0
            profiles.append(dict(source='anchor',seed=seed,**ref))
        for method in METHODS:
            path=FITS/f'{tag}_{method}_{seed}.pt'
            model,norm,summary=train(d,method,seed,path,reverse)
            elapsed.append(summary.pop('seconds'))
            log.append(dict(source=tag,**summary))
            # Never supply post-origin responses to the network.
            x={k:v for k,v in test.items() if k not in ['y','offset']}
            values=predict(model,norm,method,x,reverse)
            y=values['pred']
            if method!='gram':
                save(method,y)
                continue
            active=(x['a']!=0)[:,None,None]
            base=np.where(active,values['base'],y)
            coef=np.where(active,values['coef'],0.)
            save('sensitivity',coef)
            save('off',base)
            save('negative',base-coef)
            save('positive',base+coef)
            for key in ('velocity','cut','hidden'):
                save('state_'+key,values[key])
            prof=profile(model,norm,d,reverse)
            profiles.extend(dict(source=tag,seed=seed,**row) for row in prof)
            if reverse:
                assert prof[0]['energy']==0 and prof[0]['alignment']==0
                # Freeze predictions from reference geometry before calibrating extra arms.
                save('gram',base+coef*ref['alignment'])
                save('profile',base+coef*ref['clipped'])
                short=np.isin(test['arm'],[1,2])
                adjusted=profile(model,norm,subset(test,short),True)[0]
                save('early_fit',base+coef*adjusted['clipped'])
                profiles.append(dict(source='short',seed=seed,**adjusted))
            else:
                save('gram',y)
                axes=np.asarray([1.]+[a['clipped'] for a in prof])
                save('profile',base+coef*axes[x['a'],None,None])
                save('swap',predict(model,norm,'gram',x,permute=reassign(test,seed))['pred'])
                unmoved={**x,'x':np.broadcast_to(norm['mean'],x['x'].shape)}
                save('average_cut',predict(model,norm,'gram',unmoved)['pred'])
                erased={**x,'dose':np.exp(norm['logdose'][x['a']])*(x['a']>0)}
                save('erase_dose',predict(model,norm,'gram',erased)['pred'])
                # Compare all labels after waiting. Every prefix state is forkable.
                size=len(np.unique(x['a']))
                for key in ('cut','velocity','hidden'):
                    state=values[key][:,-1].reshape(-1,size,y.shape[-1] if key!='hidden' else 1)
                    np.testing.assert_allclose(state-state[:,:1],0,atol=1.e-12)
                alter=y.copy().reshape(-1,size,*y.shape[1:])
                alter[:,1:]=np.roll(alter[:,1:],1,axis=1)
                save('mismatch',alter.reshape(y.shape))
    # Timing records are machine measurements and are not deterministic model artefacts.
    write('log/gram_'+tag+'_times.json',elapsed)
    write(OUT/f'{tag}.json',dict(fits=log,profiles=profiles,penalties=penalties,
                                 training=sorted(set(d['line'])),test=sorted(set(test['line']))))
    out={k:np.stack(v) for k,v in each.items()}
    for key,val in z.items():
        out[key]=np.stack([val]*len(SEEDS))
    assert all(np.isfinite(v).all() for v in out.values())
    return out


def study(key):
    OUT.mkdir(parents=True,exist_ok=True)
    if key=='withdraw':
        d=exposure(load('constant'))
        e=exposure(load('withdraw'))
        output=fit_suite(key,d,e,True)
        np.savez_compressed(OUT/(key+'.npz'),**output)
    elif key=='gutu':
        d=waiting(load('early'),phase=False)
        e,c=u2os()
        output=fit_suite(key,d,e)
        np.savez_compressed(OUT/(key+'.npz'),**output,vehicles=c)
    else:
        assert key in ('single','joint','date','measured')
        d=waiting(load('early'),(0,1) if key=='joint' else (0,),restart=key=='measured')
        split=d['date' if key=='date' else 'line']
        for i,label in enumerate(np.unique(split)):
            test=split==label
            allowed=~np.isin(d['line'],d['line'][test])
            assert not (allowed&test).any() and len(np.unique(d['line'][allowed]))>=3
            tag=key+str(i)
            print('start',tag,label,flush=True)
            output=fit_suite(tag,subset(d,allowed),subset(d,test))
            np.savez_compressed(OUT/(tag+'.npz'),ids=np.flatnonzero(test),**output)
    print('done',key,flush=True)


if __name__=='__main__':
    for key in sys.argv[1:]:
        study(key)
