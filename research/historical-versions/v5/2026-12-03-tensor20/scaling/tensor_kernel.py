"""Equivalent evaluations of one CP interaction; timings measure systems costs only."""
import csv
import gzip
import itertools
import math

import numpy as np
import torch


def project(z,a,t,u,v,w,q):
    return ((z@v)*(a@w)*(t@q))@u.T


def expand(z,a,t,u,v,w,q):
    weight=torch.einsum('or,dr,ar,kr->odak',u,v,w,q).flatten(1)
    features=(z[:,:,None,None]*a[:,None,:,None]*t[:,None,None,:]).flatten(1)
    return features@weight.T


def iris_inputs(counts,annotation):
    with np.load(counts) as f:
        x,n=f['counts'],f['n']
    with gzip.open(annotation,'rt') as stream:
        rows=sorted(csv.DictReader(stream),key=lambda r:int(r['barcode_number']))
    terms=[k[6:] for k in rows[0] if k.startswith('step2_') and not k.startswith(('step2_code','step2_step3'))]
    assert len(terms)==6
    first=np.array([[int(r['step2_'+s]) for s in terms] for r in rows])
    last=np.array([[int(r['step3_'+s]) for s in terms] for r in rows])
    middles=np.flatnonzero((last==-1).all(1)&(n>=10))
    total=x.sum(1,keepdims=True)
    y=np.log1p(10000*x[:,np.argsort(-x.sum(0),kind='stable')[:64]]/np.maximum(total,1))
    centered=y[middles]-y[middles].mean(0)
    mid=centered@np.linalg.svd(centered,full_matrices=False)[2][:3].T
    z=[]; a=[]; target=[]
    for i,r in enumerate(middles):
        ends=np.flatnonzero((first==first[r]).all(1)&(last!=-1).any(1)&(n>=10))
        for l,h in itertools.combinations(ends,2):
            z.append(mid[i]);a.append(last[l]-last[h]);target.append(y[l]-y[h])
    return (np.asarray(z),np.asarray(a),np.ones((len(z),1)),np.asarray(target))


def measure_tensor(counts,annotation,device,repeats,timed):
    real=iris_inputs(counts,annotation)
    result={}
    for label,(batch,d,act,k,out,rank) in (
        ('measured_IRIS',(*[real[0].shape[0],real[0].shape[1],real[1].shape[1],1,real[3].shape[1]],3)),
        ('constructed_stress',(128,128,24,4,512,16))):
        gen=torch.Generator(device=device).manual_seed(112)
        def rand(s):
            return torch.randn(s,generator=gen,device=device)
        if label=='measured_IRIS':
            z,a,t,y=[torch.as_tensor(v,device=device,dtype=torch.float32) for v in real]
        else:
            z,a,t,y=[rand((batch,f)) for f in (d,act,k,out)]
        pars=[(rand((width,rank))/math.sqrt(width)).requires_grad_() for width in (out,d,act,k)]
        z=z.requires_grad_();a=a.requires_grad_();t=t.requires_grad_()
        tensors=[z,a,t,*pars]
        def run(fn,cap=False):
            prediction=fn(z,a,t,*pars)
            loss=(prediction-y).square().mean()
            gradients=torch.autograd.grad(loss,tensors)
            if cap: return [v.detach().cpu().clone() for v in (prediction,*gradients)]
        readings={}
        for name,fn in (('expanded',expand),('projected',project)):
            readings[name]=timed(lambda:run(fn),device,repeats)
            values=run(fn,True)
            if name=='expanded': ref=values
            else:
                diffs=[float((l-r).abs().max()) for l,r in zip(ref,values)]
                # Same AdamW optimizer, seed and factors in the first update.
                def updated(grads):
                    pp=[p.detach().clone().requires_grad_() for p in pars]
                    opt=torch.optim.AdamW(pp,lr=3e-4)
                    for p,g in zip(pp,grads): p.grad=g.to(p)
                    opt.step()
                    return [p.detach().cpu() for p in pp]
                left,right=updated(ref[4:]),updated(values[4:])
                stepdiff=max(float((l-r).abs().max()) for l,r in zip(left,right))
                assert diffs[0]<2e-4 and max(diffs[1:])<2e-4 and stepdiff<2e-4,(label,diffs,stepdiff)
        result[label]=dict(shape=[batch,d,act,k,out,rank],readings=readings,prediction_diff=diffs[0],
                           gradient_diff=max(diffs[1:]),weight_update_diff=stepdiff,
                           materialized_weight_elements=out*d*act*k,
                           learned_parameters=sum(p.numel() for p in pars))
    return result
