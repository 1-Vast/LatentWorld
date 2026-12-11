"""Held-origin RNA routing with strictly donor-separated internal calibration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
import torch

CORE = Path(os.environ.get("LATENTWORLD", "/root/autodl-tmp/lcw_five_phase_20261204.6ErK9G/core"))
ARCH = Path("/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-core-integration/architecture")
DATA = Path("/root/autodl-tmp/lcw_horizon10_20261203/source")
sys.path[:0] = [str(CORE), str(ARCH)]
from src.world.physical_time import StageClock
from src.world.model import LatentWorld
from compare import Arm, Predictor
from router import PhaseRouter

GRID = [(f,t) for t in (1.,.5,2.,.125,8.) for f in (0.,.5,1.)]


def partitions(ids, k, salt):
    order = sorted(range(len(ids)),key=lambda i: hashlib.sha256((salt+str(ids[i])).encode()).hexdigest())
    return [np.array(order[j::k],dtype=int) for j in range(k)]


def train_native(x):
    torch.manual_seed(71)
    data = torch.from_numpy(x.astype("float32"))
    net = Predictor(Arm("native"),data)
    assert isinstance(net.world, LatentWorld)
    optimizer=torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.003,weight_decay=.001)
    n,t,g=data.shape
    for _ in range(32):
        sel=torch.randint(n,(32,)); start=torch.randint(t-2,(32,))
        state=net.start(data[sel,start],start)
        loss=0
        for j in (1,2):
            state=net.step(state,torch.full((32,),24.))
            loss=loss+(net.output(state,start+j)-data[sel,start+j]).square().mean()
        optimizer.zero_grad(set_to_none=True);loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
    return net.eval()


def direct_options(train,source):
    n,t,g=train.shape
    a=train[:,:-2].reshape(-1,g)
    mu=a.mean(0);sd=np.maximum(.05,a.std(0))
    x=(a-mu)/sd;z=(source-mu)/sd
    lin=x@x.T/g;qlin=z@x.T/g
    d=np.maximum(0,lin.diagonal()[:,None]+lin.diagonal()-2*lin)
    dq=np.maximum(0,np.mean(z*z,1)[:,None]+lin.diagonal()-2*qlin)
    band=max(.01,np.median(d[d>0]) if (d>0).any() else 1.)
    target=np.stack([train[:,j:j+t-2].reshape(-1,g) for j in (1,2)],1)
    opts={}
    for kernel,K,Q in [('linear',lin,qlin),('rbf',np.exp(-d/band),np.exp(-dq/band))]:
        for keep in (0.,1.):
            y=target-keep*a[:,None,:];avg=y.mean(0)
            for penalty in (.01,.1,1.,10.):
                coef=np.linalg.solve(K+penalty*np.eye(len(x)),(y-avg).reshape(len(x),-1))
                opts[f'{kernel}-{keep}-{penalty}']=(Q@coef).reshape(-1,2,g)+avg+keep*source[:,None,:]
    return opts


def fold_features(raw,ids,genes,train,test,tag,out,write):
    order=np.argsort(-np.var(raw[train].reshape(-1,raw.shape[-1]),axis=0,dtype="float64"),kind="stable")[:64]
    x=raw[train][:,:,order].astype("float64")
    q=raw[test][:,:,order].astype("float64")
    n,t,g=q.shape
    names=tuple(map(str,genes[order])); clock=StageClock.fit(x,np.arange(t)*24,feature_names=names,condition_id='single-protocol')
    net=train_native(x)
    a=q[:,:-2].reshape(-1,g); start=np.tile(np.arange(t-2),n)
    y=np.stack([q[:,j:j+t-2].reshape(-1,g) for j in (1,2)],1)
    router=PhaseRouter(clock,x)
    batch=torch.from_numpy(a.astype("float32"))
    kws=dict(feature_names=names,condition_id='single-protocol',encode=net.start,step=net.step,decode=net.output)
    with torch.no_grad():
        paths=clock.rollout(batch,[24.,24.],**kws)
        part=clock.rollout(batch,[24.],**kws)
        nxt=clock.continue_rollout(part,[24.],step=net.step,decode=net.output)
        assert np.array_equal(paths.start_stages,nxt.start_stages)
        torch.testing.assert_close(paths.expression[:,:,1],nxt.expression[:,:,0],rtol=0,atol=0)
    p=paths.expression.double().numpy()
    e=router.evidence(a,paths.start_stages)
    np.testing.assert_allclose(softmax(e[0],1),paths.probability,atol=3e-6)
    d=direct_options(x,a)
    item=dict(y=y,p=p,e=e,ids=np.repeat(ids[test],t-2),start=start,q=a,direct=d)
    if write:
        torch.save(net.state_dict(),out/f'{tag}-native.pt')
        np.savez_compressed(out/f'{tag}-input.npz',train=train,test=test,genes=order,
                            selected_names=np.array(names),train_histories=x)
        item.update(net=net,router=router,paths=paths)
    return item


def mix(p,w):
    return np.einsum('ns,nshg->nhg',w,p)


def fitted(inner):
    risks={k:[] for k in GRID};classif={k:[] for k in GRID};direct={}
    ys=[];ps=[]
    for b in inner:
        for k in GRID:
            w=softmax(PhaseRouter.log_mass(b['e'],*k),1)
            err=np.mean((mix(b['p'],w)-b['y'])**2,axis=(1,2))
            risks[k].extend(err.tolist());classif[k].extend(-np.log(w[np.arange(len(w)),b['start']].clip(1e-14)))
        for name, v in b['direct'].items():
            direct.setdefault(name,[]).extend(np.mean((v-b['y'])**2,axis=(1,2)).tolist())
        for ix in range(len(b['y'])):
            # Per-fold panels selected by training may differ in gene order; only
            # residual inner products are pooled across splits.
            ps.append(b['p'][ix]-b['y'][ix])
    n=ps[0].shape[0]
    stack=[]
    for h in (0,1):
        gram=np.mean([v[:,h]@v[:,h].T/v.shape[-1] for v in ps],axis=0)
        opt=minimize(lambda w:w@gram@w,np.full(n,1/n),jac=lambda w:2*gram@w,
                     bounds=[(0.,1.)]*n,constraints={'type':'eq','fun':lambda w:w.sum()-1},tol=1e-10)
        assert opt.success, opt.message
        stack.append(opt.x)
    return (min(GRID,key=lambda k:np.mean(risks[k])),min(GRID,key=lambda k:np.mean(classif[k])),
            min((k for k in GRID if k[0]==0),key=lambda k:np.mean(risks[k])),
            min(direct,key=lambda k:np.mean(direct[k])),np.array(stack))


def evaluate(b,settings):
    selected,classified,tempered,dk,stack=settings
    p=b['p']; e=b['e'];q=b['q']; row=np.arange(len(q));n=len(row)
    ordinary=softmax(e[0],1); w=softmax(PhaseRouter.log_mass(e,*selected),1)
    methods=dict(candidate=mix(p,w),old=mix(p,ordinary),hard=p[row,e[0].argmax(1)],
               uniform=p.mean(1), reverse=mix(p,w[:,::-1]), known=p[row,b['start']],
               label_calibrated=mix(p,softmax(PhaseRouter.log_mass(e,*classified),1)),
               temperature=mix(p,softmax(PhaseRouter.log_mass(e,*tempered),1)),
               covariance=mix(p,softmax(e[1],1)), stack=np.einsum('hs,nshg->nhg',stack,p),
               direct=b['direct'][dk],persist=np.repeat(q[:,None],2,axis=1))
    with torch.no_grad():
        net=b['net'];router=b['router'];paths=b['paths']
        changed=router.reweight(paths,q,*selected)
        np.testing.assert_allclose(changed.mean().cpu().numpy(),methods['candidate'],atol=2e-5,rtol=2e-6)
        mid=changed.mean()[:,0].to(torch.float32)
        collapsed=[]
        for s in paths.start_stages:
            state=net.start(mid,int(s)+1)
            collapsed.append(net.output(net.step(state,torch.full((n,),24.)),int(s)+2).numpy())
        methods['collapse']=methods['candidate'].copy()
        methods['collapse'][:,1]=np.einsum('ns,sng->ng',w,np.stack(collapsed))
    return methods,w


def main(name):
    out=Path(name);out.mkdir(exist_ok=True)
    path=DATA/(name+'.npz')
    with np.load(path) as pack:
        x=pack['x'];ids=pack['groups'];genes=pack['genes'];times=pack['times']
    assert len(set(ids))==len(ids) and np.all(np.diff(times)==24) and np.isfinite(x).all()
    assert len(np.unique(genes))==len(genes)
    records={};options={};stageacc=[]
    for f,te in enumerate(partitions(ids,min(5,len(ids)),'outer')):
        tr=np.setdiff1d(np.arange(len(x)),te);inner=[]
        for inner_te in partitions(ids[tr],min(3,len(tr)),'inner'):
            va=tr[inner_te];fi=np.setdiff1d(tr,va)
            inner.append(fold_features(x,ids,genes,fi,va,'inner',out,False))
        settings=fitted(inner)
        b=fold_features(x,ids,genes,tr,te,f'fold{f}',out,True)
        pred,w=evaluate(b,settings)
        np.savez_compressed(out/f'fold{f}-scores.npz',**pred,truth=b['y'],ids=b['ids'],start=b['start'],
                            candidate_weight=w,old_weight=softmax(b['e'][0],1),candidates=b['p'],evidence=b['e'])
        options[str(f)]=[*settings[:4],settings[-1].tolist()]
        for group in ids[te]:
            ix=b['ids']==group
            records[str(group)]={k:np.sqrt(np.mean((v[ix]-b['y'][ix])**2,axis=-1)).mean(0).tolist() for k,v in pred.items()}
            stageacc.append([float((w[ix].argmax(1)==b['start'][ix]).mean()),float((b['e'][0,ix].argmax(1)==b['start'][ix]).mean())])
    scores={k:np.mean([v[k] for v in records.values()],0).tolist() for k in next(iter(records.values()))}
    ci={};rng=np.random.default_rng(784)
    for k in scores:
        diff=np.array([v['candidate'][1]-v[k][1] for v in records.values()]);boots=rng.choice(diff,(10000,len(diff))).mean(1)
        ci[k]=dict(delta=float(diff.mean()),ci=np.quantile(boots,[.025,.975]).tolist(),wins=int((diff<0).sum()))
    result=dict(input_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),donors=len(ids),times=times.tolist(),
                scores=scores,contrast_48h=ci,selected=options,per_donor=records,stage_accuracy=np.mean(stageacc,axis=0).tolist())
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    print(name,scores,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('name',choices=('strober','tcell','sleep','tcell4'))
    main(parser.parse_args().name)
