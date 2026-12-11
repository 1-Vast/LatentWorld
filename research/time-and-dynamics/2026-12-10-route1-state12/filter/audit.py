"""Frozen-state history probes, matched observed direct, resampling, and label invariance."""
from pathlib import Path
import json
import sys
import hashlib
import numpy as np
from run import load, ALPHA, D, Q, fit, apply, sortedq, advance, rmse, balance

formal, external, root=sys.argv[1],sys.argv[2],Path(sys.argv[3])
d=load(formal);e=load(external,d['axes'])
records=json.loads((root/'out/summary.json').read_text())
main={};checks={};byseed={};full={}
for f in sorted((root/'out').glob('*.npz')):
    a=np.load(f);b=np.load(root/'altered'/f.name);skip=['test_truth','external_truth']
    dif=[float(np.max(np.abs(a[k]-b[k]))) for k in a.files if k not in skip]
    assert all(v==0 for v in dif)
    checks[f.name]={'max_difference':max(dif),'arrays':len(dif)}
def partition(x):
    return x[:,0,:D],x[:,1,:D]

for study in ['Cuomo','Jerber']:
    train=(d['split']=='train')&(d['background_id']==study)
    va=(d['split']=='val')&(d['background_id']==study);te=(d['split']=='test')&(d['background_id']==study)
    pair=d['pairs']
    trainp=pair[train[pair[:,0]]]; i,j=trainp.T
    m=np.load(root/'out'/(study+'_16.npz'));p=tuple(m[k] for k in ('input_mean','input_scale','W'))
    dec=records[study+'/16'];g=dec['gain'];alpha=dec['ridge_alpha']
    sets={'train':(d,trainp),'val':(d,pair[va[pair[:,0]]]),'test':(d,pair[te[pair[:,0]]])}
    if study=='Cuomo':sets['external']=(e,e['pairs'])
    features={};results={};yy={};refs={}
    for split,(u,ix) in sets.items():
        i,j=ix.T;start=u['source'][i,:D];obs=u['half16'][j,0,:D];t,h=u['time'],u['h'];groups=u['group_id'][i]
        prior=advance(p,start,t[i],h[i])
        if split=='train':
            for group in set(groups):
                use=np.where(train&(d['group_id']!=group))[0]
                p0=fit(d['source'][use,:D],d['target'][use,:D]-d['source'][use,:D],t[use],h[use],d['group_id'][use],alpha)
                z=groups==group;prior[z]=advance(p0,start[z],t[i[z]],h[i[z]])
        posterior=sortedq(prior+g*(obs-prior))
        # Train/test representation shift: training trajectories use out-of-culture priors.
        features[split]={'posterior':posterior,'posterior_history':np.c_[posterior,start],
                         'two_observations':np.c_[start,obs],'observed_only':obs}
        refs[split]={'start':start,'middle':obs,'posterior':posterior}
        yy[split]=u['target'][j,:D];results[split]={}
        for name,q in refs[split].items():
            results[split][name+'_persistence']=rmse(q,yy[split],groups)
        if split!='train':
            new=advance(p,posterior,t[j],h[j]);results[split]['shared']=rmse(new,yy[split],groups)
            if split!='external':
                np.testing.assert_allclose(results[split]['shared']['mean'],dec['scores'][split+'/filter']['mean'])
    for name in features['train']:
        tr,va=sets['train'],sets['val'];ids,last=tr[1].T;vi,vj=va[1].T
        x=features['train'][name];tx=features['val'][name]
        baseline='middle' if name in ('observed_only','two_observations') else 'posterior'
        fits=[fit(x,yy['train']-refs['train'][baseline],d['time'][last],d['h'][last],d['group_id'][ids],al) for al in ALPHA]
        valerr=[rmse(sortedq(refs['val'][baseline]+apply(k,tx,d['time'][vj],d['h'][vj])),yy['val'],d['group_id'][vi])['mean'] for k in fits]
        m=fits[int(np.argmin(valerr))]
        for k,v in enumerate(m):full[f'{study}_{name}_weight_{k}']=v
        for split,(u,ix) in sets.items():
            i,j=ix.T
            pred=sortedq(refs[split][baseline]+apply(m,features[split][name],u['time'][j],u['h'][j]))
            results[split]['probe_'+name]=rmse(pred,yy[split],u['group_id'][i]);full[study+split+name]=pred
    main[study]=results

# Replicate held-out observation subsampling without retuning, keeping all identities fixed.
for study in ['Cuomo','Jerber']:
    m=np.load(root/'out'/(study+'_16.npz'));p=tuple(m[k] for k in ('input_mean','input_scale','W'))
    gain=records[study+'/16']['gain']
    for split,u,path in [('test',d,formal)]+([('external',e,external)] if study=='Cuomo' else []):
        with np.load(path) as raw:
            rawx=raw['source_x'][:,:,d['axes'][:32]];valid=raw['source_valid']
        ix=u['pairs'] if split=='external' else u['pairs'][(u['split'][u['pairs'][:,0]]=='test')&(u['background_id'][u['pairs'][:,0]]==study)]
        i,j=ix.T;prior=advance(p,u['source'][i,:D],u['time'][i],u['h'][i]);groups=u['group_id'][i]; target=u['target'][j,:D]
        metrics=[]
        for seed in range(20):
            observed=[]
            for k in j:
                token=str(seed)+'_'+str(u['source_id'][k]);rng=np.random.default_rng(int.from_bytes(hashlib.sha256(token.encode()).digest()[:8],'big'));bag=rawx[k][valid[k]];n=min(16,len(bag)//2)
                observed.append(np.quantile(bag[rng.permutation(len(bag))[:n]],Q,axis=0).T.flatten())
            observed=np.stack(observed);mid=sortedq(prior+gain*(observed-prior));new=advance(p,mid,u['time'][j],u['h'][j])
            full[f'{study}_{split}_seed_{seed}_filter']=new
            direct_tuple=tuple(m['direct_mid_'+k] for k in ('mean','scale','W'))
            x=u['source'][i,:D]
            direct=sortedq(x+apply(direct_tuple,np.c_[x,observed],u['time'][i],u['h'][i]+u['h'][j]))
            full[f'{study}_{split}_seed_{seed}_direct']=direct
            metrics.append([rmse(new,target,groups)['mean'],rmse(direct,target,groups)['mean']])
        v=np.asarray(metrics);byseed[study+split]={'means':v.mean(0).tolist(),'filter_range':v[:,0][[v[:,0].argmin(),v[:,0].argmax()]].tolist(),'filter_better_than_observed_direct':int((v[:,0]<v[:,1]).sum()),'draws':len(v)}
np.savez_compressed(root/'probe_predictions.npz',**full)
(root/'audit.json').write_text(json.dumps({'history':main,'mutation':checks,'resampling':byseed},indent=2))
print(byseed)
for k,v in main.items():print(k,{key:{n:round(z['mean'],5) for n,z in vals.items()} for key,vals in v.items() if key in ('test','external')})
