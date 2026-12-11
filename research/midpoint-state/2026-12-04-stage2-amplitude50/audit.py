"""Independent menu scoring, exact attainable choices and source checks."""
from collections import Counter,defaultdict
from pathlib import Path
import json
from itertools import combinations
import numpy as np
from data import ewing
from develop import OUT,METHODS,LANES,dump
from head import ridge
def cost(y,p):
    best=np.max(p);hit=np.flatnonzero(np.abs(p-best)<=1e-10)
    return float(np.max(y)-np.mean(y[hit]))
def envelope(b,r):
    # Intersection with the upper envelope: find the admissible amplitude interval for each action.
    good=[]
    for a in range(len(b)):
        lo,hi=0.,1.;ok=True
        for k in range(len(b)):
            den=r[a]-r[k];gap=b[k]-b[a]
            if abs(den)<1e-12:
                if gap>1e-10:ok=False;break
            elif den>0:lo=max(lo,gap/den)
            else:hi=min(hi,gap/den)
        if ok and lo<=hi+1e-12:good.append(a)
    return good
def test_larry():
    src=Path('../lcw_stage2_math50_20261204/outputs/G-csf__M-csf.npz')
    a=np.load(src);e=a['truth']-a['common'];r=a['interaction']-a['common']
    power=np.mean(r*r);c=np.mean(r*e);w=np.clip(c/power,0,1)
    rm=lambda x:float(np.sqrt(np.mean((a['truth']-x)**2)))
    return dict(lambda_oracle=float(w),improves_until=float(2*c/power),oracle_rmse=rm(a['common']+w*r),
                direct_rmse=rm(a['direct']),common=rm(a['common']),full=rm(a['interaction']))
def main():
    primary=json.load(open('results.json'))['panels'];extra=json.load(open('secondary.json'))['panels']
    maxerr=0.;n_checks=0;ident=0.;bound=0.;primary_diag={};pooled=[];frequency={};rstable=[];agree={}
    d,_=ewing(); index={(v,c):i for i,(v,c) in enumerate(zip(d.ids,d.context))}
    for label,res in {**primary,**extra}.items():
        keyrows=json.load(open(OUT/(label+'_index.json')))
        stat=defaultdict(lambda:defaultdict(list));di=defaultdict(list); ct=defaultdict(Counter)
        with np.load(OUT/(label+'.npz')) as ar:
            for row in keyrows:
                k=row['key']+'/';b=ar[k+'b'];y=ar[k+'y'];person=row['origin']
                for path in res['metrics']:
                    p=ar[k+path]
                    if p.ndim==1:p=p[None]
                    stat[path][person].append(np.mean([cost(y,q) for q in p]))
                if label=='Ewing_pair':
                    i=index[(person,row['stage'])];ct['truth'][d.acts[np.argmax(y)]]+=1
                    tr=np.array(row['training']);fit=d.y[np.isin(d.ids,tr)];pool=fit.mean(0)
                    pooled.append(cost(y,pool))
                    rep=d.all_doses[i,3];winners=np.argmax(rep,axis=0)
                    rstable.append(len(set(winners))==1)
                    for mode in METHODS:
                        tag='forecast/'+mode+'/';p=ar[k+tag+'full'];pred=ar[k+tag+'gate']
                        choices=envelope(b,p-b);gain=cost(y,b)-(y.max()-max(y[choices]))
                        di[mode+'_possible_gain'].append(float(gain))
                        di[mode+'_can_outperform'].append(float(gain>1e-9))
                        di[mode+'_number_reachable'].append(len(choices))
                        di[mode+'_can_reach_best'].append(int(np.argmax(y) in choices))
                        ct[mode][d.acts[np.argmax(pred)]]+=1
                        qt=ar[k+tag+'swap'][0];di[mode+'_own_swap_same_pick'].append(int(np.argmax(qt)==np.argmax(pred)))
                        e=pred-y;I,J=np.triu_indices(len(e),1)
                        ident=max(ident,abs(np.sum((e[I]-e[J])**2)-len(e)*np.sum((e-e.mean())**2)))
                        t=np.argmax(y);spo=np.max(y[t]-y+2*(pred-pred[t]))
                        bound=max(bound,max(0,cost(y,pred)-spo))
                    ct['direct_ungated'][d.acts[np.argmax(ar[k+'forecast/mse/direct'])]]+=1
            if label=='Ewing_pair':
                primary_diag={k:float(np.mean(v)) for k,v in di.items()}
                frequency={k:dict(v) for k,v in ct.items()}
        for method,by in stat.items():
            for u,vals in by.items():
                maxerr=max(maxerr,abs(np.mean(vals)-res['metrics'][method]['by_origin'][u]));n_checks+=1
            v=np.mean([np.mean(vals) for vals in by.values()]);maxerr=max(maxerr,abs(v-res['metrics'][method]['regret']))
    # A frozen linear value projection commutes with a ridge transition when the same training design and penalty are used.
    xx=d.start[:,:80]-d.start[:,:80].mean(0);delta=(d.middle-d.start)[:,:80]
    W=np.random.default_rng(401).normal(size=(80,11));a=ridge(xx,delta)@W;bb=ridge(xx,delta@W)
    commute=float(np.max(abs(a-bb)))
    assert maxerr<1e-9 and ident<1e-8 and bound<1e-9 and commute<1e-8
    dump('audit.json',dict(checks=n_checks,max_regret_error=maxerr,pairwise_identity=ident,spo_bound_violation=bound,linear_commutation=commute,
          larry=test_larry(),ewing_primary=primary_diag,choices=frequency,full_stage_pooled_training_only=float(np.mean(pooled)),
          same_winner_three_technical_fraction=float(np.mean(rstable)),distinct_origins=4,distinct_menus=12))
if __name__=='__main__':main()

