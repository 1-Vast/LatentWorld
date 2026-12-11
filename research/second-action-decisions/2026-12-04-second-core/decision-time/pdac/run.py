import itertools, json
from functools import lru_cache
from pathlib import Path

import numpy as np

GRID=tuple(itertools.product(('linear','rbf'),(.03,.3,3.)))
RANKS=(1,2,5)


def kernel(train,test,kind):
    mu=train.mean(axis=0)
    a,b=train-mu,test-mu
    scale=max(1e-16,np.mean((a*a).sum(axis=1)))
    k,c=(a@a.T)/scale,(b@a.T)/scale
    if kind=='rbf':
        d=np.diag(k)
        k=np.exp(-.5*np.maximum(0,d[:,None]+d-2*k))
        c=np.exp(-.5*np.maximum(0,(b*b).sum(axis=1)[:,None]/scale+d-2*c))
    return k,c


def infer(x, xt, y, target):
    # Remove the cohort effect per regimen and the training patient's level for a given chemo.
    common=np.nanmean(y,axis=0)
    residual=y-common
    residual-=np.nanmean(residual,axis=1,keepdims=True)
    residual=np.nan_to_num(residual)
    _,_,axes=np.linalg.svd(residual.reshape(-1,y.shape[-1]),full_matrices=False)
    labs=[]
    for rank in RANKS:
        v=axes[:rank]
        regressed=(residual@v.T)@v[:,target]
        labs.append(regressed)
    labels=np.concatenate(labs,axis=1)
    out=[]
    for typ in ('linear','rbf'):
        k,c=kernel(x,xt,typ)
        cm=k.mean(axis=0)
        ck=k-cm[None,:]-cm[:,None]+k.mean()
        cc=c-cm[None,:]-c.mean(axis=1,keepdims=True)+k.mean()
        for alpha in (.03,.3,3.):
            coef=np.linalg.solve(ck+alpha*np.eye(len(k)),labels-labels.mean(axis=0))
            pr=labels.mean(axis=0)+cc@coef
            out.append(pr.reshape(len(xt),len(RANKS),-1)+common[:,target])
    return common[:,target],np.stack(out)


def item(truth,scores):
    seen=np.isfinite(truth)
    if np.all(~seen):
        return None
    p=scores[seen]; t=truth[seen]; best=t.max()
    ix=np.flatnonzero(seen)[np.isclose(p,p.max(),atol=1e-12,rtol=0)]
    return {'choice':ix.tolist(),'score':float(truth[ix].mean()),'best':float(best),
            'regret':float(best-truth[ix].mean()),'hit':float(np.mean(abs(truth[ix]-best)<1e-12))}


class Task:
    def __init__(self,y,x,context,probe_scores):
        self.y=y
        self.xr=x
        self.context=context
        self.probe_scores=probe_scores
        self.universe=np.arange(len(y)) if context=='probes' else np.flatnonzero(np.isfinite(x).all(axis=1))

    def features(self,c):
        if self.context=='rna':
            return self.xr
        return self.probe_scores[:,:2,(c+1)%self.y.shape[-1]]

    @lru_cache(None)
    def predict(self,train,h,c):
        ids=list(train); x=self.features(c)
        baseline,pr=infer(x[ids],x[[h]+ids],self.y[ids],c)
        return baseline,pr

    def outer(self,h,c):
        avail=self.universe[np.isfinite(self.features(c)[self.universe]).all(axis=1)]
        if h not in avail:
            return {}
        train=tuple(int(a) for a in avail if a!=h)
        dev=np.zeros((len(GRID),len(RANKS),2))
        for hold in train:
            sub=tuple(a for a in train if a!=hold)
            _,vr=self.predict(sub,hold,c)
            truth=self.y[hold,:,c]
            seen=np.isfinite(truth)
            for k in range(len(GRID)):
                for ri in range(len(RANKS)):
                    pr=vr[k,0,ri]
                    dev[k,ri]+=[item(truth,pr)['regret'],np.mean((pr[seen]-truth[seen])**2)]
        baseline,vr=self.predict(train,h,c)
        # Evaluate each fixed rank with the exact same hyperparameter budget.
        output={'common':baseline}
        for ri,rank in enumerate(RANKS):
            k=min(range(len(GRID)),key=lambda k:tuple(dev[k,ri]))
            tag=f'rank{rank}' if rank!=5 else 'direct'
            output[tag]=vr[k,0,ri]
            output[tag+'_swap']=vr[k,1:,ri].mean(axis=0)
        return output

    def run(self):
        shape=self.y.shape
        predictions={}
        for h in self.universe:
            for c in range(shape[-1]):
                for mode,val in self.outer(int(h),c).items():
                    if mode not in predictions:
                        predictions[mode]=np.full(shape,np.nan)
                    predictions[mode][h,:,c]=val
        return predictions


def evaluate(y,pred,pats,epi):
    summary={}
    opportunity={}
    for scope,full in [('complete',True),('available',False)]:
        ref=pred['common']; mask=np.isfinite(ref).all(axis=1)
        if full:
            mask &= np.isfinite(y).all(axis=1)
        summary[scope]={}
        for name,p in pred.items():
            bypatient={}; outcomes=[]
            for h in range(len(y)):
                seq=[]
                for c in np.flatnonzero(mask[h]):
                    m=item(y[h,:,c],p[h,:,c]);m['post_id']=int(c)
                    seq.append(m)
                if seq:
                    bypatient[str(pats[h])]=seq
                    outcomes.append([np.mean([q[k] for q in seq]) for k in ['regret','hit','score']])
            a=np.mean(outcomes,axis=0)
            summary[scope][name]=dict(regret=float(a[0]),hit=float(a[1]),score=float(a[2]),by_patient=bypatient)
        if full:
            # Oracle subject to one fixed prime choice per chemo for all eligible people.
            wt=mask.astype(float)/np.maximum(mask.sum(axis=1,keepdims=True),1)
            denom=np.count_nonzero(mask.any(axis=1))
            regret=0.; diversity={}; best_indices={}
            for c in range(y.shape[-1]):
                use=mask[:,c]
                if not use.any():continue
                vals=y[use,:,c]; w=wt[use,c]
                loss=(vals.max(axis=1,keepdims=True)-vals)*w[:,None]
                candidate=loss.sum(axis=0)
                regret+=candidate.min()/denom
                best_indices[str(c)]=str(epi[candidate.argmin()])
                k,count=np.unique(vals.argmax(axis=1),return_counts=True)
                diversity[str(c)]={str(epi[a]):int(v) for a,v in zip(k,count)}
            opportunity=dict(complete_menus=int(mask.sum()),patients=denom,clairvoyant_shared_regret=float(regret),chosen=best_indices,best_prime_counts=diversity)
    return dict(scopes=summary,opportunity=opportunity)


def main():
    d=np.load('data.npz'); y=d['y']; x=d['rna']
    result={}; all_pred={}
    for yi,outcome in enumerate(['SBliss','ECGain']):
        for context in ['rna','probes']:
            key=outcome+'_'+context
            task=Task(y[yi],x,context,y[0])
            pr=task.run()
            result[key]=evaluate(y[yi],pr,d['pats'],d['epi'])
            for name,v in pr.items():
                all_pred[key+'_'+name]=v
            task.predict.cache_clear()
            a=result[key]
            print(key,a['opportunity']['patients'],a['opportunity']['complete_menus'],round(a['opportunity']['clairvoyant_shared_regret'],5),[(k,round(v['regret'],5),round(v['hit'],3)) for k,v in a['scopes']['complete'].items()],flush=True)
    Path('results.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    np.savez_compressed('predictions.npz',**all_pred)


if __name__=='__main__':
    main()

