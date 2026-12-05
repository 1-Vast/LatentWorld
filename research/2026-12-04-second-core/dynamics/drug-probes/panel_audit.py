"""Post-lock audit of whether maximizing the training objective predicts better held decisions."""
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from run import LAM, eligible, loss, make_base, read, readouts, split_inner


def audit(name):
    d=read(name);forecast=np.load('locked/'+name+'-forecast.npz');details=json.load(open('locked/'+name+'-fit.json')); checks=[];saved={}
    for j,(tr,te) in enumerate(d['folds']):
        p,q=[forecast[f'{j}/{k}'] for k in ('pool','menu')];fit,dev=split_inner(tr,d['ids']);fit,dev,tr,te=[eligible(d,i,p,q) for i in (fit,dev,tr,te)];y=d['y'];a,b=np.triu_indices(len(fit),1);ok=d['stage'][fit][a]==d['stage'][fit][b];a,b=a[ok],b[ok]
        yp=y[fit][:,p];yq=y[fit][:,q];winner=np.nanargmax(yq,axis=1);wt=.5*((yq[a,winner[a]]-yq[a,winner[b]])+(yq[b,winner[b]]-yq[b,winner[a]]));wt=np.maximum(np.nan_to_num(wt),0);gap=((yp[a]-yp[b])/np.maximum(yp.std(0),1e-8))**2/2
        allsets=np.array(list(itertools.combinations(range(len(p)),4)));obj=[];reg=[];cost=set(details[str(j)]['picks']['cost']);chosen=next(k for k,x in enumerate(allsets) if set(d['act'][p[x]])==cost)
        bv=make_base(d,fit,dev,np.r_[p,q]);bt=make_base(d,tr,te,np.r_[p,q]);reps=1 if d['rep'] is None else 3
        for subset in allsets:
            obj.append(wt@(1-np.exp(-gap[:,subset].sum(1)))/max(wt.sum(),1e-10));validation=[loss(readouts(bv,yp,y[dev][:,p],subset,'assimilated',l),y[dev][:,q]).mean(0) for l in LAM]; l=LAM[min(range(len(LAM)),key=lambda i:(validation[i][0],validation[i][4]))]; vals=[]
            for r in range(reps):
                probes=y[te][:,p] if reps==1 else d['rep'][te][:,p,r];truth=y[te][:,q] if reps==1 else np.delete(d['rep'][te][:,q],r,axis=2).mean(2)
                prediction=readouts(bt,y[tr][:,p],probes,subset,'assimilated',l);errs=loss(prediction,truth)[:,0];vals.append(np.mean([errs[d['ids'][te]==u].mean() for u in set(d['ids'][te])]))
            reg.append(np.mean(vals))
        obj=np.array(obj);reg=np.array(reg);rho=spearmanr(obj,-reg).statistic if len(np.unique(reg))>1 and len(np.unique(obj))>1 else np.nan
        checks.append(dict(fold=j,panels=len(obj),greedy_fraction_of_opt=float(obj[chosen]/max(obj.max(),1e-12)),objective_rank_of_greedy=int((obj>obj[chosen]+1e-12).sum()+1),
                           blind_regret_rank_of_greedy=int((reg<reg[chosen]-1e-12).sum()+1),spearman_training_objective_to_negative_blind_regret=float(rho) if np.isfinite(rho) else None,
                           blind_regret=float(reg[chosen]),median_blind_regret=float(np.median(reg)),oracle_blind_regret=float(reg.min())))
        for a,v in [('stimuli',allsets),('training_objective',obj),('blind_regret',reg)]:saved[str(j)+'/'+a]=v
    np.savez_compressed('audit-'+name+'.npz',**saved);return checks


if __name__=='__main__':
    import sys
    name=sys.argv[1];data=audit(name);Path('audit-'+name+'.json').write_text(json.dumps(data,indent=2));print(name,data)
