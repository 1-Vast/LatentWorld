"""Recalculate matched-marginal association scores and the fixed-reference gradient."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import train


def basepair(p,k):
    p=torch.as_tensor(p,dtype=torch.float64)
    if k.ndim==2:k=np.broadcast_to(k,(len(p),*k.shape)).copy()
    return train.balance(p,torch.tensor(k)).numpy()


def score(panel,y,group,tr):
    w=np.load(panel+'-forecast.npz')
    te=w['test']
    fixed=train.reference(y[tr],np.ones(len(tr),bool))
    pp=w['pair conditional/own/p']
    jj=w['pair conditional/own/j']
    truth,u=train.outcomes(y[te])
    variants={
        'conditioned':jj,
        'same p ordinary fixed reference':basepair(pp,fixed),
        'same p wrong ancestor association':basepair(pp,w['pair conditional/wrong/j']),
        'same p direct joint association':basepair(pp,w['direct joint/own/j']),
        'same p kernel joint association':basepair(pp,np.maximum(w['direct kernel joint/own/j'],1e-14)),
        'independent given same p':pp[:,:,None]*pp[:,None,:],
    }
    result={}
    for tag,j in variants.items():
        err=-np.einsum('nij,nij->n',u,np.log(np.maximum(j,1e-20)))
        agreement=np.einsum('nii->n',j-u)
        result[tag]={'mean_pair_logloss':float(err.mean()),'agreement_rmse':float(np.sqrt((agreement**2).mean()))}
    recalc={}
    for key in w.files:
        if key.endswith('/p'):
            tag=key[:-2]; j=w[tag+'/j'];p=w[key]
            ll1=np.sum(-truth*np.log(np.maximum(p,1e-20)),1)
            ll2=-np.einsum('nij,nij->n',u,np.log(np.maximum(j,1e-20)))
            recalc[tag]=[float(ll1.mean()),float(ll2.mean())]
    keys=sorted(set(k.split('/')[0] for k in recalc))
    # A literal derivative check at a holdout input, using the true pair table and
    # a different pair table with exactly the same marginal.
    i=int(np.argmax(np.count_nonzero(truth,axis=1)))
    logit=np.log(pp[i])
    ua=u[i];ub=np.outer(truth[i],truth[i]); slope=[]
    def loss(a,pair):
        prob=np.exp(a-a.max());prob/=prob.sum()
        return -(pair*np.log(np.maximum(basepair(prob[None],fixed)[0],1e-25))).sum()
    for col in range(len(logit)):
        dx=np.zeros_like(logit);dx[col]=1e-4
        slope.append([(loss(logit+dx,r)-loss(logit-dx,r))/(2e-4) for r in (ua,ub)])
    diff=float(np.max(abs(np.diff(slope,axis=1))))
    return result,recalc,dict(max_fixed_gradient_difference=diff,
                              largest_change_in_pair_target=float(np.max(abs(ua-ub))),
                              fixed_margins_error=float(np.max(abs(ua.sum(0)-ub.sum(0)))),
                              max_rebalanced_marginal_error=max(float(abs(v.sum(2)-pp).max()) for v in variants.values()))


def main():
    a=np.load('umbilical.npz'); out={};main_score=json.loads(Path('scores.json').read_text());delta=[];n=0
    for c in ('DMSO','UM171'):
        for e in ('A','B'):
            key=c+'-'+e; tr=np.flatnonzero((a['condition']==c)&(a['experiment']!=e))
            cond,repeat,check=score(key,a['y'].astype(float),a['groups'],tr)
            for tag,values in repeat.items():
                delta.extend(np.abs(np.asarray(values)-main_score[key]['scores'][tag]).tolist())
            n+=2*len(repeat)
            out[key]={'fixed_margin_scores':cond,'derivative':check}
    out['audit']={'scores':n,'max_abs_score_difference':max(delta)}
    if len(sys.argv)>1:
        p=Path(sys.argv[1]);nn=0;mx=0.
        for f in Path('.').glob('*-forecast.npz'):
            if not (p/f).exists():continue
            old=np.load(f);new=np.load(p/f);assert set(old)==set(new)
            for k in old:
                mx=max(mx,float(np.max(abs(old[k]-new[k]))));nn+=1
        out['replay']={'arrays':nn,'max_abs_difference':mx}
    Path('verification.json').write_text(json.dumps(out,indent=2))
    print(out['audit'],out.get('replay'))


if __name__=='__main__':main()
