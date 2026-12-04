"""Independent assay of candidate-disagreement directions in an endpoint readout."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from experiment import DATA, PhaseRouter, fold_features, partitions, fitted, mix


def inputs(name):
    if name=='cuomo':
        f=np.load('/root/autodl-tmp/lcw_three_tests_20261202a/development-panels.npz')
        x=f['Cuomo_x']; ids=f['Cuomo_group']; roles=f['Cuomo_split']
        train,dev,test=[np.flatnonzero(roles==k) for k in ('train','dev','test')]
        assert not set(ids[train])&set(ids[test]) and not set(f['Cuomo_donor'][train])&set(f['Cuomo_donor'][test])
        return x,ids,np.arange(x.shape[-1]).astype(str),[(train,test,[(train,dev)])]
    if name=='late':
        with gzip.open(DATA/'counts.txt.gz','rt') as f:
            header=[s.rsplit('_',1) for s in next(f).split()[1:]]
            rows=[line.split() for line in f if line.strip()]
        columns={(s,int(d)):i for i,(s,d) in enumerate(header)}
        ids=np.array(sorted({s for s,_ in columns if all((s,j) in columns for j in range(8,13))}))
        early={s for s in ids if all((s,j) in columns for j in range(8))}
        tr=np.flatnonzero(np.isin(ids,sorted(early)));te=np.flatnonzero(~np.isin(ids,sorted(early)))
        assert len(te)==6
        counts=np.array([r[1:] for r in rows],float)
        transformed=np.log1p(1.e6*counts/counts.sum(axis=0))
        x=transformed[:,[[columns[s,j] for j in range(8,13)] for s in ids]].transpose(1,2,0).astype('float32')
        genes=np.array([r[0] for r in rows])
        plans=[(tr,te)]
    else:
        f=np.load(DATA/(name+'.npz'));x=f['x'];ids=f['groups'];genes=f['genes']
        plans=[(np.setdiff1d(np.arange(len(x)),te),te) for te in partitions(ids,min(5,len(ids)),'outer')]
    return x,ids,genes,[(tr,te,[(np.setdiff1d(tr,tr[j]),tr[j]) for j in partitions(ids[tr],min(3,len(tr)),'inner')])
                       for tr,te in plans]


def project(b,route,dk,perm=None,reverse=False):
    p=b['p']; w=softmax(PhaseRouter.log_mass(b['e'],*route),1)
    if reverse:w=w[:,::-1]
    m=mix(p,w);d=b['direct'][dk];diff=m-d
    z=p-p.mean(1,keepdims=True)
    if perm is not None:z=z[:,:,:,perm]
    _,sv,V=np.linalg.svd(z.transpose(0,2,1,3),full_matrices=False)
    active=sv>1e-6*np.maximum(sv[...,:1],1e-10)
    projected=np.einsum('nhk,nhkg->nhg',np.einsum('nhg,nhkg->nhk',diff,V)*active,V)
    remainder=diff-projected
    return d,projected,remainder


def slopes(inner,route,dk,perm=None):
    sumxx=np.zeros((2,2));sumxy=np.zeros((2,2))
    for b in inner:
        d,p,r=project(b,route,dk,perm)
        for i,term in enumerate((p,r)):
            sumxx[:,i]+=(term**2).sum((0,2));sumxy[:,i]+=(term*(b['y']-d)).sum((0,2))
    single=np.clip(sumxy.sum(1)/np.maximum(sumxx.sum(1),1e-12),0,1)
    coeff=np.clip((sumxy+.1*sumxx*single[:,None])/(1.1*sumxx+1.e-12),0,1)
    return single,coeff


def main(name):
    out=Path('projected')/name;out.mkdir(exist_ok=True,parents=True)
    x,ids,genes,plans=inputs(name); record={};fits={}
    for f,(tr,te,sub) in enumerate(plans):
        inner=[fold_features(x,ids,genes,a,b,'inner',out,False) for a,b in sub]
        selected,_,_,dk,_=fitted(inner)
        held=fold_features(x,ids,genes,tr,te,f'fold{f}',out,True)
        d,p,r=project(held,selected,dk)
        single,coef=slopes(inner,selected,dk)
        methods={'projected':d+coef[:,0,None]*p+coef[:,1,None]*r,
                 'scalar':d+single[:,None]*(p+r),'direct':d,'world':d+p+r,'fixed':d+p}
        _,rp,rr=project(held,selected,dk,reverse=True)
        methods['reverse']=d+coef[:,0,None]*rp+coef[:,1,None]*rr
        for i in range(32):
            perm=np.random.default_rng(933+i).permutation(64)
            _,rp,rr=project(held,selected,dk,perm)
            _,c=slopes(inner,selected,dk,perm)
            methods[f'shuffle{i}']=d+c[:,0,None]*rp+c[:,1,None]*rr
        for group in np.unique(held['ids']):
            idx=held['ids']==group
            record[str(group)]={k:np.sqrt(((a[idx]-held['y'][idx])**2).mean(-1)).mean(0).tolist() for k,a in methods.items()}
        fits[str(f)]=dict(coeff=coef.tolist(),single=single.tolist(),direct=dk,train_subjects=sorted(map(str,set(ids[tr]))),
                          test_subjects=sorted(map(str,set(ids[te]))),route=selected)
        np.savez_compressed(out/f'fold{f}-projected.npz',**methods,truth=held['y'],groups=held['ids'],
                            candidate_predictions=held['p'],evidence=held['e'],direct_prediction=d,
                            routed_component=p,uniform_component=r)
    scores={k:np.mean([v[k] for v in record.values()],0).tolist() for k in next(iter(record.values()))}
    diffs={};rng=np.random.default_rng(677)
    for key in ['direct','scalar','world','fixed','reverse']:
        v=np.array([o['projected'][1]-o[key][1] for o in record.values()]);ci=np.quantile(rng.choice(v,(10000,len(v))).mean(1),[.025,.975])
        diffs[key]=dict(delta=float(v.mean()),ci=ci.tolist(),wins=int((v<0).sum()))
    shuffled=[scores[f'shuffle{i}'][1] for i in range(32)]
    result=dict(scores={k:v for k,v in scores.items() if not k.startswith('shuffle')},
                n_groups=len(record),matched_random_axis_48h=shuffled,contrasts=diffs,per_group={k:{j:z for j,z in v.items() if not j.startswith('shuffle')} for k,v in record.items()},fits=fits)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(name,result['scores'], 'shuffles no worse',sum(v<=scores['projected'][1] for v in shuffled),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study');main(p.parse_args().study)
