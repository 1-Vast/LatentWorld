"""Independent functional scoring, repeat agreement and balanced information-matched direct controls."""
import sys,os,json
from itertools import combinations
from pathlib import Path
import numpy as np
import run

OUT=Path(sys.argv[1])
clean={}
for name,groups,tags,x,rep,meta in run.panels():
    with np.load(OUT/(name+'_predictions.npz')) as p:
        rows=p['rows']; y=rep.mean(-1); ng,ns,na=y.shape; aa,bb=np.triu_indices(na,1)
        original=json.loads((OUT/'summary.json').read_text())[name]['metrics']
        err=[]; by={};tech={};extra={};delta={}
        for key,m in original.items():
            pred=p[key]; truth=y[rows]; e=(pred-truth)
            pair=np.sqrt(np.mean((e[...,aa]-e[...,bb])**2,axis=-1))
            g=e[:,0]-e[:,1]
            between=np.sqrt(np.mean((g[...,aa]-g[...,bb])**2,axis=-1))
            chosen=pred.argmax(-1)
            r=truth.max(-1)-np.take_along_axis(truth,chosen[...,None],axis=-1)[...,0]
            err.extend([abs(pair.mean()-m['pair_rmse']),abs(between.mean()-m['differential_pair_rmse']),abs(r.mean()-m['menu_regret'])])
            by[key]=[pair[rows==l].mean() for l in range(ng)]
            tech[key]=[float(np.mean(rep[rows][...,q].max(-1)-np.take_along_axis(rep[rows][...,q],chosen[...,None],axis=-1)[...,0])) for q in range(rep.shape[-1])]
        # More powerful direct model with equal contribution from each observed input block.
        direct={}
        for f,held in enumerate(rows):
            tr=np.setdiff1d(np.arange(ng),held); w=np.load(OUT/f'{name}_weights_{f}.npz')
            sel,obs=w['sel'],w['obs']
            for key in ('direct_start','balanced_partial','balanced_measured','measured_only'):
                for s in range(ns):
                    if key=='direct_start': blocks=[x[:,0]]
                    elif key=='balanced_partial':blocks=[x[:,0],x[:,s+1,sel[obs]]]
                    elif key=='balanced_measured':blocks=[x[:,0],x[:,s+1]]
                    else:blocks=[x[:,s+1]]
                    def score(train,test,alpha,rbf,save=None):
                        K=np.zeros((len(train),len(train)));Kq=np.zeros((len(test),len(train)))
                        for b in blocks:
                            mu=b[train].mean(0);sd=np.maximum(.3,b[train].std(0));u=(b[train]-mu)/sd;v=(b[test]-mu)/sd
                            a=u@u.T/b.shape[1];c=v@u.T/b.shape[1]; norm=max(1.e-4,a.diagonal().mean())
                            if rbf:
                                c=np.exp(-np.maximum(0,(v*v).mean(1)[:,None]+a.diagonal()[None,:]-2*c)/(2*norm))
                                a=np.exp(-np.maximum(0,a.diagonal()[:,None]+a.diagonal()[None,:]-2*a)/(2*norm))
                            else: a=a/norm;c=c/norm
                            K+=a/len(blocks);Kq+=c/len(blocks)
                        coef=np.linalg.solve(K+alpha*np.eye(len(K)),y[train,s]-y[train,s].mean(0))
                        if save is not None: save.update(K=K,Kq=Kq,coef=coef,alpha=alpha,rbf=rbf,train=train,held=test)
                        return y[train,s].mean(0)+Kq@coef
                    grid=[(a,b) for a in (.1,1.,10.) for b in (0,1)]
                    losses=[np.mean([run.paired(score(tr[tr!=v],[v],a,b)-y[[v],s]) for v in tr]) for a,b in grid]
                    alpha,rbf=grid[int(np.argmin(losses))]
                    lock={}; pred=score(tr,held,alpha,rbf,lock);d=direct.setdefault(key,np.empty((len(rows),2,ns,na)));d[f,:,s]=pred
                    np.savez_compressed(OUT/f'{name}_{key}_{f}_{s}.npz',**lock)
        for k,d in direct.items():
            e=d-y[rows];pc=run.paired(e);reg=y[rows].max(-1)-np.take_along_axis(y[rows],d.argmax(-1)[...,None],axis=-1)[...,0]
            extra[k]={'pair':float(pc.mean()),'differential':float(run.paired(e[:,0]-e[:,1]).mean()),'regret':float(reg.mean())}
        for c in ('swap_predicted','common','direct_start'):
            delta[c]=np.round(np.array(by[c])-by['open'],5).tolist()
        np.savez_compressed(OUT/(name+'_extra.npz'),**direct)
        clean[name]=dict(absolute_max_error=float(max(err)),recomputed_metrics=len(err),technical_regret=tech,extra_direct=extra,open_improvement_in_pair_rmse_per_lineage_vs=delta)
(OUT/'verification.json').write_text(json.dumps(clean,indent=2))
print([(k,d['absolute_max_error'],d['extra_direct']) for k,d in clean.items()])
