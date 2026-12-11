"""Replay candidate paths, isolate routing limits, and carry decoder residuals."""
import argparse
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from scipy.optimize import minimize
from experiment import DATA, Predictor, Arm


@torch.no_grad()
def array(x):
    return x.detach().cpu().numpy().astype('float64')


@torch.no_grad()
def starts(net, source, s):
    state=net.start(torch.as_tensor(source,dtype=torch.float32),s)
    decoded=array(net.output(state,s))
    return state, source-decoded


@torch.no_grad()
def learn(net,x):
    start=np.tile(np.arange(x.shape[1]-1),len(x))
    source=x[:,:-1].reshape(-1,64);future=x[:,1:].reshape(-1,64)
    state,e=starts(net,source,torch.from_numpy(start))
    p=array(net.output(net.step(state,torch.full((len(e),),24.)),torch.from_numpy(start+1)))
    target=future-p
    base=np.clip(np.sum(e*target)/max(np.sum(e*e),1e-8),0.,1.)
    _,_,vt=np.linalg.svd(e,full_matrices=False)
    v=vt[:8].T
    u=e@v;truth=target@v
    ss=(u*u).sum(0)
    shrink=.2*np.mean(ss)+1e-8
    keep=np.clip(((u*truth).sum(0)+base*shrink)/(ss+shrink),0.,1.)
    return base, v, keep


def closest(p,y,w):
    n,g=p.shape
    e=p-y; gram=e@e.T/g
    opt=minimize(lambda v:v@gram@v,w,jac=lambda v:2*gram@v,
                 bounds=[(0.,1.)]*n,constraints={'type':'eq','fun':lambda a:a.sum()-1},tol=1e-10,
                 options={'maxiter':300})
    assert opt.success and opt.fun<=w@gram@w+1e-7, opt.message
    return opt.x@p


@torch.no_grad()
def main(name):
    out=Path(name)
    with np.load(DATA/(name+'.npz')) as data: all_x=data['x']; ids=data['groups']
    ref=json.loads((out/'summary.json').read_text())
    records=defaultdict(dict); counts={};maxerr=0.
    for f,params in ref['selected'].items():
        with np.load(out/f'fold{f}-input.npz') as m:
            tr=m['train'];te=m['test'];genes=m['genes'];x=all_x[tr][:,:,genes].astype(float)
            np.testing.assert_array_equal(m['train_histories'],x)
        q=all_x[te][:,:,genes].astype(float); count,t,_=q.shape; n=count*(t-2)
        origin=q[:,:-2].reshape(n,64)
        b=np.load(out/f'fold{f}-scores.npz')
        net=Predictor(Arm("native"),torch.as_tensor(x,dtype=torch.float32)).eval()
        net.load_state_dict(torch.load(out/f'fold{f}-native.pt',weights_only=True))
        g0,V,keep=learn(net,x)
        counts[f]={'global':float(g0),'directions':keep.tolist()}
        w=b['candidate_weight']; paths=b['candidates'];target=b['truth']
        pred={key:b[key][:,1].copy() for key in ['candidate','old','direct','collapse','known','uniform','persist']}
        pred['hull_oracle']=np.stack([closest(p[:,1],y[1],wi) for p,y,wi in zip(paths,target,w)])
        for key in ['own_reencoded','full_residual','global_residual','modal_residual','shuffled_residual']:
            pred[key]=np.zeros((n,64))
        # When a test fold has one donor use a deterministic same-stage training donor for the swap.
        swapped=(np.roll(q,1,0) if count>1 else x[:1])[:,:-2].reshape(n,64)
        for s in range(t-2):
            state,res=starts(net,origin,s)
            _,wrong=starts(net,swapped,s)
            for j in (1,2):
                state=net.step(state,torch.full((n,),24.))
                measured=array(net.output(state,s+j));maxerr=max(maxerr,float(abs(measured-paths[:,s,j-1]).max()))
                if j==1:
                    restarted,_=starts(net,measured,s+1)
                    reencoded=array(net.output(net.step(restarted,torch.full((n,),24.)),s+2))
            for key,delta in [('own_reencoded',reencoded-measured),('full_residual',res),('global_residual',g0*g0*res),
                              ('modal_residual',g0*g0*res+((res@V)*(keep**2-g0**2))@V.T),
                              ('shuffled_residual',g0*g0*wrong+((wrong@V)*(keep**2-g0**2))@V.T)]:
                pred[key]+=w[:,s,None]*(measured+delta)
        for donor in ids[te]:
            select=b['ids']==donor
            records[str(donor)]={k:float(np.sqrt(((v[select]-target[select,1])**2).mean(1)).mean()) for k,v in pred.items()}
        np.savez_compressed(out/f'fold{f}-diagnosis.npz',**pred,ids=b['ids'],truth=target[:,1],basis=V,keep=keep,global_gain=g0)
    assert maxerr < 1e-7
    scores={k:np.mean([a[k] for a in records.values()]) for k in next(iter(records.values()))}
    rng=np.random.default_rng(945); diff={}
    for mode in ['hull_oracle','modal_residual','candidate']:
        diff[mode]={}
        for k in ['direct','full_residual','global_residual','own_reencoded','shuffled_residual','old','collapse','candidate']:
            v=np.array([a[mode]-a[k] for a in records.values()]); ci=np.quantile(rng.choice(v,(10000,len(v))).mean(1),[.025,.975])
            diff[mode][k]=dict(gap=float(v.mean()),ci=ci.tolist(),wins=int(sum(v<0)))
    result=dict(scores=scores,per_donor=records,contrasts=diff,rat_confirmatory_for_residual=(name=="rat"),
                replay_max_error=maxerr,fits=counts)
    (out/'diagnosis.json').write_text(json.dumps(result,indent=2));print(name,scores)


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('name')
    main(ap.parse_args().name)
