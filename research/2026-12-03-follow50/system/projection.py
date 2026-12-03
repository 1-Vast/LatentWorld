import json
import numpy as np
import torch
from world import HERE,OUTERS,trained,evaluate,measures
from identifiability import ft

@torch.no_grad()
def project(m,p,fr,ts):
    x=p['x'];mid=m.path(x,p['days'],False)[:,1];pa=[i for i in fr if p['mask'][i]]
    real=p['y'][pa,2];ref=[x[fr].mean(0),mid[fr].mean(0)];ro=[x[pa].mean(0),real.mean(0)]
    def q(a,r):return (ft(m,a)-ft(m,r[1][None])).numpy().astype(float)
    D=np.concatenate((q(mid[fr],ref),q(real,ro)));u,s,v=np.linalg.svd(D,full_matrices=True)
    rank=(s>1e-7*s[0]).sum();P=v[:rank].T@v[:rank]
    def obs():return np.concatenate([m.functional(x[fr],mid[fr],ref,p['base'],p['u_scale']).numpy().ravel(),
                                       m.functional(x[pa],real,ro,p['base'],p['u_scale']).numpy().ravel()])
    before=obs();old=m.drug[1].numpy().copy()
    base=evaluate(m,p,fr,ts,False,True)
    m.drug[1].copy_(torch.from_numpy(old@P).float())
    after=evaluate(m,p,fr,ts,False,True);err=float(abs(obs()-before).max())
    assert err<1.e-6
    return dict(rank=int(rank),train_max=err,weight_fraction=float(np.linalg.norm(old-old@P)/np.linalg.norm(old)),orig=measures(ts,base),new=measures(ts,after)),base['pred'],after['pred']
def main():
    torch.set_num_threads(1);out={};pred={}
    for seed in (37,89):
        parts=[]
        for fold,t in enumerate(OUTERS):
            ts=list(t);fr=[i for i in range(6) if i not in ts]
            conf=json.loads((HERE/f'{fold}-open'/'lock.json').read_text())['config']
            m,p=trained(fr,conf,'full',False,seed);a,b,c=project(m,p,fr,ts);parts.append(a)
            pred[f'{seed}_{fold}_before']=b;pred[f'{seed}_{fold}_after']=c
        result={k:{s:float(np.mean([r[s] for a in parts for r in a[k].values()])) for s in ['regret','hit','pair','contrast']} for k in ('orig','new')}
        out[seed]=dict(folds=parts,summary=result)
    (HERE/'projection.json').write_text(json.dumps(out,indent=2,allow_nan=False));np.savez_compressed(HERE/'projection.npz',**pred)
if __name__=='__main__':main()
