"""Score held physical cultures, retain grouping and distinguish paired counterfactual predictions."""
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp

from data import arrays
from experiment import geometry,prepare,predict


d=arrays();index=np.flatnonzero(d['split']=='external');pr=np.load('locked/pred.npz')
eq=lambda a,b:np.array_equal(a,b) if a.dtype.kind in 'US' else np.array_equal(a,b,equal_nan=True)
for folder in ['replay','poison']:
    v=np.load(folder+'/pred.npz')
    assert set(v.files)==set(pr.files) and all(eq(v[k],pr[k]) for k in pr.files)
assert np.array_equal(pr['well'],d['well'][index])
with open('locked/weights.pkl','rb') as f:models=pickle.load(f)
y,m=d['y'][index],d['m'][index];o=d['o'][index];groups=d['group'][index];a=d['a'][index]
scores={};decisions={};complete={}
def grouped_loss(guess,mid):
    records=[]
    for group in sorted(set(groups)):
        ix=np.flatnonzero(groups==group);a0=ix[a[ix]==0];a1=ix[a[ix]==1]
        real=(y-m)[a1].mean()-(y-m)[a0].mean()
        delta=(guess-mid)[a1].mean()-(guess-mid)[a0].mean()
        records.append([group,float(np.mean((guess[ix]-y[ix])**2)),delta-real,delta,real])
    return records

for kind,(cfg,model) in models.items():
    kind0=kind.split('-')[0]
    for mode in (['own','skip','swap'] if kind in ('signed','free') else ['own']):
        end=pr[kind+'/'+mode+'/te'];mid=pr[kind+'/'+mode+'/tm']
        assert np.max(abs(end-predict(d,index,d['te'][index],kind0,cfg,model,mode)))<1e-12
        name=kind+'-'+mode;complete[name]=grouped_loss(end,mid)
        if kind in ('signed','free') and mode=='own':
            k=cfg[0];restart=end+np.exp(-k*(pr['te']-pr['tm'])/24)*(m-mid)
            complete[kind+'-observed']=grouped_loss(restart,m)
    if kind in ('signed','free','direct'):
        diff=pr[kind+'/a1']-pr[kind+'/a0']
        decisions[kind]=dict(min=float(diff.min()),max=float(diff.max()),positive=int((diff>1e-10).sum()),near_zero=int((abs(diff)<1e-10).sum()))

fit=np.flatnonzero(d['split']=='fit');dev=np.flatnonzero(d['split']=='dev');cfg=models['direct'][0]
tmp=prepare(d,fit,'direct',cfg)
pin=predict(d,dev,d['tm'][dev],'direct',cfg,tmp);pout=predict(d,dev,d['te'][dev],'direct',cfg,tmp)
res=d['m'][dev]-pin;gamma=float(np.clip(res@(d['y'][dev]-pout)/(res@res+1e-10),0,1.5))
end=pr['direct/own/te'];mid=pr['direct/own/tm']
for name,c in [('direct-observed',gamma),('direct-observed-carry',1.)]:
    complete[name]=grouped_loss(end+c*(m-mid),m)

for metric,rows in complete.items():
    scopes={'all':rows,**{j:[r for r in rows if r[0].split('/')[0]==j] for j in np.unique(pr['plate'])},
            **{'h'+str(h):[r for r in rows if r[0].endswith('/'+str(h))] for h in (12,36,72)}}
    scores[metric]={}
    for name,rr in scopes.items():
        z=np.array([r[1:] for r in rr])
        scores[metric][name]={'well_rmse':float(np.sqrt(z[:,0].mean())),'action_difference_rmse':float(np.sqrt((z[:,1]**2).mean())),'arm_sign_agreement':int(np.sum(np.sign(z[:,3])==np.sign(z[:,2]))),'contrasts':len(z)}

rng=np.random.default_rng(81241);effects=[]
for group in sorted(set(groups)):
    i=np.flatnonzero(groups==group);t=pr['te'][i];z1=(y-m)[i[a[i]==1]];z0=(y-m)[i[a[i]==0]]
    b=rng.choice(z1,(4000,len(z1))).mean(1)-rng.choice(z0,(4000,len(z0))).mean(1);delta=z1.mean()-z0.mean()
    e={'group':group,'additional_dose_growth_difference':float(delta),'within_plate_well_bootstrap_95':np.quantile(b,[.025,.975]).tolist(),'wells_by_arm':[len(z0),len(z1)],'elapsed_after_decision_hours':float(np.mean(t-pr['h'][i]))}
    for kind in ('signed','free','direct'):
        e[kind+'_same_start_increment']=float(np.mean(pr[kind+'/a1'][i]-pr[kind+'/a0'][i]))
        e[kind+'_parallel_arm_prediction']=next(r[3] for r in complete[kind+'-own'] if r[0]==group)
    effects.append(e)

# Independent numerical integration, carrying both latent coordinates through switches.
bb=[]
cfg,(settings,w)=models['signed'];k,tau=cfg[:2]
for row in index[::5]:
    line=d['line'][row];ref,gm,gs=settings[line];wi=w.reshape(-1,4)[list(settings).index(line)]
    f=np.clip((d['grow'][row]-gm)/(2*gs),-1,1);nu=wi[0]+f*wi[1];de=wi[2]*(1-f)/2+wi[3]*(1+f)/2
    start=d['t0'][row]/24;end=d['te'][row]/24;H=d['h'][row]/24
    bounds=sorted(set([start,end]+[v for v in (0,1,H,H+1) if start<v<end]));state=[d['o'][row],0.]
    for l,r in zip(bounds,bounds[1:]):
        mid=(l+r)/2;on=float(0<=mid<1 or (d['a'][row] and H<=mid<H+1))
        sol=solve_ivp(lambda tt,s:[nu-k*(s[0]-ref)-de*s[1],(on-s[1])/tau],(l,r),state,rtol=1e-10,atol=1e-12)
        state=sol.y[:,-1]
    expected=predict(d,[row],np.array([d['te'][row]]),'signed',cfg,(settings,w))[0];bb.append(abs(state[0]-expected))
assert max(bb)<1e-7
group_size={s:int(np.sum(pr['plate']==s)) for s in np.unique(pr['plate'])}
out={'metrics':scores,'contrasts':effects,'same_start':decisions,'estimated_restart_coefficient_direct':gamma,'n_test_rows':len(index),'n_physical_wells':len(set(zip(pr['plate'],pr['well']))),'n_test_plates':len(group_size),'signed_vs_free_max_difference':float(np.max(abs(pr['signed/own/te']-pr['free/own/te']))),'training_heldover_batches':sorted(set(d['batch'][index]))}
Path('scores.json').write_text(json.dumps(out,indent=2));check={'forecast_arrays_replayed':len(pr.files),'arrays_equal_after_test_endpoint_and_midpoint_poison':len(pr.files),'weight_reloaded':True,'independently_integrated_paths':len(bb),'max_abs_integration_discrepancy':max(bb),'full_endpoint_and_action_predictions':len(index),'predecision_time_max_relative_to_action':float(np.max(pr['tm']-pr['h']))}
Path('verify.json').write_text(json.dumps(check,indent=2));print({k:v['all'] for k,v in scores.items()});print(check)
