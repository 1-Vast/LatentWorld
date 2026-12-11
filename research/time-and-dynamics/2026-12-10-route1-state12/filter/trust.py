"""Post-hoc evaluated, training-cross-fitted threshold for observation-conditioned forecasts."""
from pathlib import Path
import json
import sys
import numpy as np
from run import load, fit, advance, sortedq, balance, report, D

root=Path(__file__).resolve().parent
d=load(sys.argv[1]);ext=load(sys.argv[2],d['axes']);chu=np.load(root.parent/'external_new/predictions.npz')
result={}; saved={}
ma=np.load(root/'out/Cuomo_16.npz')
for s in ('Cuomo','Jerber'):
    filters=json.loads((root/'out/summary.json').read_text())[s+'/16']
    w=np.load(root/'out'/(s+'_16.npz')); p=tuple(w[n] for n in ('input_mean','input_scale','W'))
    tr=(d['split']=='train')&(d['background_id']==s); pairs=d['pairs'];a,b=pairs[tr[pairs[:,0]]].T
    groups=d['group_id']; h=d['h']; t=d['time'];x=d['source'][:,:D];y=d['target'][:,:D]
    innovation=np.zeros(len(a))
    for group in np.unique(groups[a]):
        keep=tr&(groups!=group); chosen=groups[a]==group;i=a[chosen];j=b[chosen]
        pp=fit(x[keep],y[keep]-x[keep],t[keep],h[keep],groups[keep],filters['ridge_alpha'])
        prior=advance(pp,x[i],t[i],h[i]);obs=d['half16'][j,0,:D]
        innovation[chosen]=np.sqrt(((prior-obs)**2).mean(1))
    order=np.argsort(innovation); threshold=float(innovation[order][np.searchsorted(np.cumsum(balance(groups[a])[order]),.95)])
    support=set(zip(t[b],h[b]));saved[s+'_training_innovation']=innovation;saved[s+'_training_cultures']=groups[a]
    for dataset,u in [(s,d)]+([('HUES8',ext),('Chu',None)] if s=='Cuomo' else []):
        if u is None:
            i,j,k=chu['window_times'].T;t0=i/24;h1=(j-i)/24;t1=j/24;h2=(k-j)/24;g=np.full(len(i),'H9');start=chu['persist_start'];obs=chu['persist_partial'];target=chu['truth'];original=chu['updated']
        else:
            pairs=u['pairs'];mask=u['split'][pairs[:,0]]=='test'
            if u is d:mask&=u['background_id'][pairs[:,0]]==s
            i,j=pairs[mask].T;t0=u['time'][i];t1=u['time'][j];h1=u['h'][i];h2=u['h'][j];g=u['group_id'][i];start=u['source'][i,:D];obs=u['half16'][j,0,:D];target=u['target'][j,:D]
            original=w[('test' if u is d else 'external')+'/filter']
        prior=advance(p,start,t0,h1)
        prediction=advance(p,sortedq(prior+filters['gain']*(obs-prior)),t1,h2)
        np.testing.assert_allclose(prediction,original)
        innovation=np.sqrt(((prior-obs)**2).mean(1))
        support_flag=np.array([(v,z) not in support for v,z in zip(t1,h2)])
        chosen=innovation>threshold
        losses={'filter':np.sqrt(((prediction-target)**2).mean(1)),'hold':np.sqrt(((obs-target)**2).mean(1))}
        res={'calibrated_on':s,'threshold':threshold,'windows':len(g),'rmse_filter':report(losses['filter'],g),'rmse_hold':report(losses['hold'],g)}
        for name,alarm in [('innovation',chosen),('schedule',support_flag),('either',chosen|support_flag)]:
            # Analytic expected error under random within-culture permutation of the same flags.
            prob=np.array([alarm[g==group].mean() for group in g])
            loss=np.where(alarm,losses['hold'],losses['filter'])
            res[name]={'flagged':int(alarm.sum()),'total':len(g),'macro_flag_rate':report(alarm,g)['mean'],
                       'rmse':report(loss,g),'random_expected_rmse':report(prob*losses['hold']+(1-prob)*losses['filter'],g)}
            saved[dataset+'_'+name+'_forecast']=np.where(alarm[:,None],obs,prediction)
            saved[dataset+'_'+name+'_alarm']=alarm
        result[dataset]=res;saved[dataset+'_innovation']=innovation;saved[dataset+'_truth']=target
np.savez_compressed(root/'trust_predictions.npz',**saved)
(root/'trust.json').write_text(json.dumps(result,indent=2))
print({k:(v['threshold'],v['innovation']['flagged'],v['windows'],v['innovation']['rmse']['mean'],v['innovation']['random_expected_rmse']['mean'],v['either']['rmse']['mean']) for k,v in result.items()})
