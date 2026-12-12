"""Recompute effect magnitudes, correspondence, choices and ensemble attribution from sealed arrays."""
import csv
import json
from pathlib import Path

import numpy as np

from sources import sha,write


ROOT=Path('studies/branch_angle')
FIELDS=('primary','switch','all_regret','switch_regret','wide_cos','switch_cos','all_direction','switch_direction')


def read(path):
    return list(csv.DictReader(path.open()))


def ctr(q):
    return q-q.mean(-1,keepdims=True)


def energy(z):
    # Projection onto the unit stay vs mean-of-switches axis.
    return (z@np.asarray([3.,-1.,-1.,-1.]))**2/12


def cosine(a,b):
    x,y=ctr(a),ctr(b)
    return ((x*y).sum(-1)/np.maximum(np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1),1.e-10)).mean()


def compare(y,p,option):
    delta=p[:,:,None]-p[:,None,:]
    truth=y[:,:,None]-y[:,None,:]
    i,j=np.triu_indices(len(option),1)
    i,j=np.array(option)[i],np.array(option)[j]
    a,b=truth[:,i,j],delta[:,i,j]
    hit=np.where(abs(b)<=1.e-8,.5,(a*b>0).astype(float))
    m=p[:,option]
    take=m<=m.min(1,keepdims=True)+1.e-8
    target=y[:,option]
    regret=(((target-target.min(1,keepdims=True))*take).sum(1)/take.sum(1)).mean()
    return float(hit[np.abs(a)>1.e-8].mean()),float(regret),float(cosine(target,m))


def contrasts(v,primary):
    return v[...,[2,2,2]]-v[...,[0,1,3]] if primary else v[...,[1,1,2]]-v[...,[2,3,3]]


def audit():
    data=Path('studies/position_input/score.npz')
    assert sha(data)==json.loads(Path('evidence/position_inputs.json').read_text())['roles'][data.name]
    actual=dict(np.load(data))
    daily=read(Path('evidence/branch_daily.csv'))
    diff=[]
    rows=[]
    inverse={}
    references={}
    for tag,budget in [('main','full'),('boundary','full'),('main','timed')]:
        file=ROOT/tag/(budget+'.npz')
        meta=json.loads(file.with_suffix('.json').read_text())
        assert sha(file)==meta['sha256'] and meta['reverse_equal']
        references[tag+'_'+budget]=meta['max_reference']
        pred=dict(np.load(file))
        masks=[(actual['day']==day)&(actual['dose']==dose)
               for day in (1,2,3) for dose in (1.,3.164,10.)]
        raw=actual['boundary' if tag=='boundary' else 'values']
        op=raw[:,12]-raw[:,4]
        y=np.array([[op[m&(actual['arm']==a)].mean() for a in range(4)] for m in masks])
        e=energy(y)
        den=(ctr(y)**2).sum(1)
        np.testing.assert_allclose(den,e+(ctr(y[:,1:])**2).sum(1),atol=1.e-13,rtol=0.)
        inverse[tag]=dict(stay_pooled=e.sum()/den.sum(),stay_mean_share=(e/den).mean())
        for model,f in pred.items():
            well_change=f[:,:,:,9]-f[:,:,:,1]
            v=np.stack([well_change[:,m].mean(1) for m in masks],1)
            assert v.shape==(5,9,4)
            p=v.mean(0)
            r=next(a for a in daily if (a['tag'],a['timing'],a['method'],a['day'],a['seed'])==
                   (tag,budget,model,'all','mean'))
            all_dir,all_reg,wide=compare(y,p,(0,1,2,3))
            switch_dir,switch_reg,narrow=compare(y,p,(1,2,3))
            scores=(all_reg,switch_reg,wide,narrow,all_dir,switch_dir)
            for name,value in zip(FIELDS[2:],scores):
                diff.append(abs(value-float(r[name])))
            for metric in FIELDS[:2]:
                vec,target=(contrasts(q,metric=='primary') for q in (v,y))
                mean=vec.mean(0)
                loss=np.mean((vec-target)**2)
                spread=np.mean((vec-mean)**2)
                mse=np.mean((mean-target)**2)
                diff.extend((abs(mse-loss+spread),abs(np.sqrt(mse)-float(r[metric]))))
                for seed,a in zip((61,419,2053,4099,8209),vec):
                    row=next(q for q in daily if (q['tag'],q['timing'],q['method'],q['day'],q['seed'])==
                             (tag,budget,model,'all',str(seed)))
                    diff.append(abs(np.sqrt(np.mean((a-target)**2))-float(row[metric])))
                z=ctr(p)
                frac=np.divide(energy(p),np.maximum((z*z).sum(-1),1.e-20))
                rows.append(dict(tag=tag,budget=budget,method=model,metric=metric,seed_mse=loss,
                             spread=spread,ensemble_mse=mse,stay_fraction=frac.mean()))
    assert max(diff)<1.e-11 and np.isfinite(diff).all()
    with Path('evidence/branch_ensemble.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    write('evidence/branch_verified.json',dict(values=len(diff),max_abs=max(diff),
          stay_energy=inverse,max_forward=references))


if __name__=='__main__':
    audit()
