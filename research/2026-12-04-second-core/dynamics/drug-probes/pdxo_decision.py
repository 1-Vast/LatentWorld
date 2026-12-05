"""First new source for selecting measurement panels by actual out-of-source regret."""
import itertools
import json
from pathlib import Path
import sys

import numpy as np

import pdxo
from run import LAM,eligible,loss,make_base,menu,readouts,split_inner


def freeze(folder,poison=False):
    d=pdxo.load(None);arrays={};notes=[];sets=list(itertools.combinations(range(12),4));Path(folder).mkdir(exist_ok=True)
    for j,(alltr,te) in enumerate(d['folds']):
        fit,dev=split_inner(alltr,d['ids']);p,q=menu(d,fit);fit,dev,tr,test=[eligible(d,i,p,q) for i in [fit,dev,alltr,te]]
        y=d['y'].copy();dd={**d,'y':y};obs=np.isfinite(y[test[:,None],q]);
        if poison:y[test[:,None],q]=np.where(obs,999.,np.nan)
        scores=np.zeros(len(sets));squared=np.zeros(len(sets));act=np.r_[p,q];col=[[] for _ in sets];budget=4
        for inner in range(3):
            val=tr[np.arange(len(tr))%3==inner];t=tr[np.arange(len(tr))%3!=inner];B=make_base(dd,t,val,act)
            for k,sel in enumerate(sets):
                yp=readouts(B,y[t][:,p],y[val][:,p],sel,'assimilated',1.);err=loss(yp,y[val][:,q]);scores[k]+=np.sum((err[:,0]+err[:,1])*.5);squared[k]+=err[:,4].sum()
        idx=int(np.lexsort((np.arange(len(sets)),squared,scores))[0]);selected=sets[idx]
        bv=make_base(dd,fit,dev,act);bt=make_base(dd,tr,test,act);out={'test':test,'menu':q,'probes':p[list(selected)],'training_costs':scores/len(tr),'training_MSE':squared/len(tr)}
        for method in ['assimilated','ridge','joint','kernel','svd']:
            v=[loss(readouts(bv,y[fit][:,p],y[dev][:,p],selected,method,l),y[dev][:,q]).mean(0) for l in LAM];li=min(range(3),key=lambda i:(v[i][0],v[i][4]));out[method]=readouts(bt,y[tr][:,p],y[test][:,p],selected,method,LAM[li]);
        arrays.update({str(j)+'/'+k:v for k,v in out.items()});notes.append(dict(fold=j,choices=len(sets),chosen_rank_by_inner_cost=1,tied_for_min_cost=int(np.sum(np.isclose(scores,scores.min(),atol=1e-12,rtol=0.))),probe_ids=d['act'][p[list(selected)]].tolist()))
    np.savez_compressed(Path(folder)/'pdxo-decision.npz',**arrays);(Path(folder)/'pdxo-decision.json').write_text(json.dumps(notes,indent=2))


def evaluate():
    d=pdxo.load(None);z=np.load('locked/pdxo-decision.npz');re=np.load('replay/pdxo-decision.npz');p=np.load('poison/pdxo-decision.npz');assert set(z.files)==set(re.files)==set(p.files);assert all(np.array_equal(z[k],re[k],equal_nan=True) and np.array_equal(z[k],p[k],equal_nan=True) for k in z.files)
    methods=['assimilated','ridge','joint','kernel','svd'];vals={m:[] for m in methods}
    for j in range(len(d['folds'])):
        h=str(j)+'/';y=d['y'][z[h+'test']][:,z[h+'menu']]
        for m in methods: vals[m].extend(loss(z[h+m],y).tolist())
    result={m:dict(zip(['regret','top3_regret','hit1','hit3','MSE'],np.mean(v,axis=0))) for m,v in vals.items()};out={'mean':result,'n_patients':len(vals['assimilated']),'reproduced_arrays':len(z.files),'poison_difference':0,'choices':json.loads(Path('locked/pdxo-decision.json').read_text())};Path('pdxo-direct-criterion.json').write_text(json.dumps(out,indent=2));print(result)


if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze(sys.argv[2],sys.argv[2]=='poison')
    else:evaluate()
