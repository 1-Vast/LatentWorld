"""Learn observable future-response coordinates using partially observed trajectories."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

BASE=Path("/root/autodl-tmp")
sys.path.append(str(BASE/"lcw_fivephase_scigeneralization_20261204a"))
from rna import groups,SOURCE


def load(which):
    if which=="larry":
        d=np.load(BASE/"lcw_nativebranch_20261204.ep0kPF/cells.npz")
        a=d["target"].astype(float);n=d["count"]
        mid=(n[:,1:3]>0).all(1);label=(n[:,3:] >0).all(1)
        return ([a[:,0]],a[:,1]-a[:,2],a[:,3]-a[:,4],mid,label,
                d["ids"].astype(str),d["fold"],np.zeros(len(n)),None)
    d=np.load(SOURCE)
    source=np.flatnonzero((d["bg"]=="A549")&(d["h"]==24))
    pos={int(v):i for i,v in enumerate(source)}
    x=d["x"][source].astype(float)
    mid=d["y"][source]-x
    target=np.zeros_like(x);absolute=np.zeros_like(x)
    p,q=d["pairs"].T
    ix=[pos[int(i)] for i in p]
    target[ix]=d["y"][q]-d["x"][q]
    absolute[ix]=d["y"][q]
    label=np.zeros(len(x),bool);label[ix]=True
    assert len(set(ix))==len(ix)
    drug=d["drug"][source]
    old=np.load(BASE/"lcw_fivephase_scigeneralization_20261204a/results/chain-pred.npz")
    assert np.array_equal(old["p"],p) and np.array_equal(old["q"],q)
    frozen=np.zeros_like(x);frozen[ix]=old["direct_direct"]
    dose=d["dose"][source].astype(float).reshape(-1,1)
    return ([x,d["fp"][source].astype(float),dose], mid.astype(float),target,np.ones(len(x),bool),label,
            drug,groups(d["drug"],5)[source],dose.ravel(),(absolute,frozen))


def unitweights(ids):
    _,inverse,counts=np.unique(ids,return_inverse=True,return_counts=True)
    return 1/(counts[inverse]*len(counts))


def features(blocks,ids,tr):
    w=unitweights(ids[tr]);parts=[]
    for block in blocks:
        center=w@block[tr]
        scale=np.sqrt(w@((block[tr]-center)**2))
        parts.append((block-center)/np.maximum(scale,.05)/np.sqrt(block.shape[1]))
    x=np.column_stack(parts)
    return np.column_stack([np.ones(len(x)),x])


def matrix(phi,ids,idx):
    w=unitweights(ids[idx]);cov=phi[idx].T@(w[:,None]*phi[idx])
    eye=np.eye(len(cov))*(.1*cov[1:,1:].trace()/max(len(cov)-1,1))
    eye[0,0]=0.
    return cov+eye+1.e-9*np.eye(len(cov))


def moment(phi,target,ids,idx):
    return phi[idx].T@(unitweights(ids[idx])[:,None]*target[idx])


class ResponseCoordinates:
    def __init__(self,weights,axes,mean):
        self.weights=weights
        self.axes=axes
        self.mean=mean

    def step(self,phi):
        return phi@self.weights

    def contrast(self,state):
        return self.mean+state@self.axes


def cross_teacher(m,c,ids,matched,middle,permutation=None):
    prediction=np.zeros_like(c);count=np.zeros(len(c))
    if permutation is not None:
        m=m[permutation]
    for group in np.unique(ids[matched]):
        tr=matched[ids[matched]!=group]
        # Incomplete groups that also have some labels get their own held-group teacher.
        q=middle[(ids[middle]==group)|~np.isin(ids[middle],ids[matched])]
        if not len(q):continue
        phi=features([m],ids,tr)
        coef=np.linalg.solve(matrix(phi,ids,tr),moment(phi,c,ids,tr))
        prediction[q]+=phi[q]@coef
        count[q]+=1
    assert np.all(count[middle]>0)
    prediction[middle]/=count[middle,None]
    return prediction


def train(block,m,y,ids,folds,st,mid,labeled,fold,out,poison=False):
    train=np.flatnonzero(folds!=fold)
    te=np.flatnonzero((folds==fold)&labeled)
    tr=train[labeled[train]];tm=train[mid[train]];both=train[mid[train]&labeled[train]]
    assert not set(ids[tr])&set(ids[te])
    if poison:
        y=y.copy();m=m.copy();y[folds==fold]=100.;m[folds==fold]=-72.
    phi=features(block,ids,train)
    wc=unitweights(ids[tr]);mu=wc@y[tr]
    _,_,v=np.linalg.svd((y[tr]-mu)*np.sqrt(wc[:,None]),full_matrices=False)
    axes=v[:2];c=(y-mu)@axes.T
    teacher=cross_teacher(m,c,ids,both,tm)
    perm=np.arange(len(m));rng=np.random.default_rng(1901+fold)
    for s in np.unique(st[tm]):
        ix=tm[st[tm]==s];perm[ix]=rng.permutation(ix)
    faux=cross_teacher(m,c,ids,both,tm,perm)
    cov=matrix(phi,ids,train);real=moment(phi,c,ids,tr)
    updates={"rank2_direct":real,
             "corrected":real+.5*(moment(phi,teacher,ids,tm)-moment(phi,teacher,ids,both)),
             "teacher_shuffled":real+.5*(moment(phi,faux,ids,tm)-moment(phi,faux,ids,both)),
             "plain_distill":.5*real+.5*moment(phi,teacher,ids,tm)}
    predictions={};fitted={};collapse=0.
    for key,b in updates.items():
        fitted[key]=np.linalg.solve(cov,b)
        module=ResponseCoordinates(fitted[key],axes,mu)
        predictions[key]=module.contrast(module.step(phi[te]))
        collapsed=phi[te]@(fitted[key]@axes)+mu
        collapse=max(collapse,float(np.abs(collapsed-predictions[key]).max()))
    # The difference from source-only rank-two regression is the candidate's update.
    # Swap only this difference, retaining each test sample's own direct component.
    increment=predictions["corrected"]-predictions["rank2_direct"]
    swap=np.arange(len(te))
    swaps=[]
    for i,row in enumerate(te):
        peer=np.flatnonzero((ids[te]!=ids[row])&(st[te]==st[row]))
        if len(peer):
            swaps.append(increment[peer].mean(0))
        else:
            swaps.append(np.zeros(increment.shape[1]))
    predictions["swap"]=predictions["rank2_direct"]+np.asarray(swaps)
    w_full=np.linalg.solve(matrix(phi,ids,tr),moment(phi,y-mu,ids,tr))
    predictions["full_direct"]=mu+phi[te]@w_full
    raw=phi[:,1:]
    dist=cdist(raw[tr],raw[tr],"sqeuclidean")
    scale=max(np.median(dist[np.triu_indices(len(tr),1)]),1.e-5)
    k=np.exp(-dist/scale);kw=np.sqrt(wc)
    coef=kw[:,None]*np.linalg.solve(kw[:,None]*k*kw[None,:]+.1*np.eye(len(k)),kw[:,None]*(y[tr]-mu))
    predictions["kernel_direct"]=mu+np.exp(-cdist(raw[te],raw[tr],"sqeuclidean")/scale)@coef
    m_observed=features([m],ids,both)
    xm=np.linalg.solve(matrix(phi,ids,tm),moment(phi,m_observed,ids,tm))
    my=np.linalg.solve(matrix(m_observed,ids,both),moment(m_observed,c,ids,both))
    predictions["linear_chain"]=mu+(phi[te]@xm@my)@axes
    predictions["common"]=np.stack([y[tr[st[tr]==s]].mean(0) if np.any(st[tr]==s) else mu for s in st[te]])
    if not poison:
        np.savez_compressed(out/f"weights-{fold}.npz",x=phi[te],rows=te,mu=mu,axes=axes,
                            teacher=teacher[tm],tr=tr,tm=tm,both=both,**fitted)
    return predictions,te,collapse


def summary(ids,pred,target):
    return {str(g):float(np.sqrt(((pred[ids==g]-target[ids==g])**2).mean(1)).mean()) for g in np.unique(ids)}


def main(which,root):
    block,m,y,mid,labels,ids,folds,stage,extra=load(which)
    out=root/which;out.mkdir(parents=True,exist_ok=True)
    scores={};all_idx=[];coll=0.;leak=0.
    for f in range(5):
        a,te,d=train(block,m,y,ids,folds,stage,mid,labels,f,out)
        b,_,_=train(block,m,y,ids,folds,stage,mid,labels,f,out,True)
        leak=max(leak,max(float(abs(a[k]-b[k]).max()) for k in a));coll=max(coll,d)
        for k,v in a.items():scores.setdefault(k,[]).append(v)
        all_idx.extend(te)
    assert leak<1.e-10 and coll<1.e-10
    rows=np.array(all_idx);table={k:np.concatenate(v) for k,v in scores.items()}
    np.savez_compressed(out/"predictions.npz",rows=rows,group=ids[rows],y=y[rows],**table)
    units={k:summary(ids[rows],v,y[rows]) for k,v in table.items()}
    loss={k:np.mean(list(v.values())) for k,v in units.items()}
    audit={}
    rng=np.random.default_rng(194)
    for key,val in units.items():
        diff=np.array([units["corrected"][i]-val[i] for i in val]);index=rng.integers(len(diff),size=(2500,len(diff)))
        audit[key]=dict(delta=diff.mean(),ci=np.quantile(diff[index].mean(1),[.025,.975]).tolist(),wins=int(np.sum(diff<0)))
    note={}
    if extra is not None:
        absolute,previous=extra
        note={k:float(np.mean(list(summary(ids[rows],block[0][rows]+v,absolute[rows]).values()))) for k,v in table.items()}
        note["archived_full_direct"]=float(np.mean(list(summary(ids[rows],previous[rows],absolute[rows]).values())))
    return dict(scores=loss,by_unit=units,comparisons=audit,absolute_endpoint=note,
                linear_folding_max=coll,poison_max=leak,label_rows=len(rows),
                origin_rows=len(ids),both=int(np.sum(mid&labels)),groups=len(np.unique(ids[rows])))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);a=p.parse_args()
    result={}
    for study in ("larry","sciplex"):
        result[study]=main(study,a.out)
        print(study,result[study]["scores"],flush=True)
    (a.out/"coordinates.json").write_text(json.dumps(result,indent=2,allow_nan=False))
