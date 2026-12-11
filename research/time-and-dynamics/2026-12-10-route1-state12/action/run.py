"""Identity-matched sister-aliquot functional readout under repeated protocol stages."""
from pathlib import Path
from itertools import combinations
import sys, os, json, hashlib
import numpy as np

ROOT=Path('/root/autodl-tmp')
OUT=Path(sys.argv[1]).resolve()
OUT.mkdir(exist_ok=True,parents=True)
P=64

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def panels():
    source=ROOT/'lcw_different100_8mTduj'
    meta=json.loads((source/'metadata.json').read_text())
    tags=['ec2_low','vdc3_low','ec3_low']
    groups=sorted(set.intersection(*(set(meta[k]['ids']) for k in tags)))
    xs=[];ys=[]
    with np.load(source/'stages.npz') as data:
        for k in tags:
            idx=[meta[k]['ids'].index(g) for g in groups]
            start=data[k+'_start'][idx]; mid=data[k+'_mid'][idx]
            if xs:np.testing.assert_array_equal(xs[-1],start)
            else:xs.append(start)
            xs.append(mid);ys.append(data[k+'_assays'][idx])
    yield 'CHLA9',np.array(groups),tags,np.stack(xs,1),np.stack(ys,1),dict(source_hash=digest(source/'stages.npz'),metadata_hash=digest(source/'metadata.json'),input_profile='individual bulk RNA counts aggregated by gene, log1p CPM',full_dose_axis=False,source_commit='cf3339178d4cae794a6603638d886bdce3169915',actions=meta[tags[0]]['acts'])
    src=ROOT/'lcw_stage2_amplitude50_20261204'
    sys.path.insert(0,str(src))
    import data as panel_data
    wd=Path.cwd();os.chdir(src)
    try:d,rest=panel_data.ewing()
    finally:os.chdir(wd)
    groups=np.unique(d.ids)
    xs=[];ys=[]
    for g in groups:
        ix=[np.flatnonzero((d.ids==g)&(d.context==k)).item() for k in ['AC','AF','AI']]
        ri=[np.flatnonzero((rest.ids==g)&(rest.context==k)).item() for k in ['CF','FI']]
        arr=np.concatenate([d.start[ix[:1]],d.middle[ix]])
        np.testing.assert_array_equal(arr[1:3],rest.start[ri]);np.testing.assert_array_equal(arr[2:4],rest.middle[ri])
        xs.append(arr);ys.append(d.all_doses[ix,3,:,:])
    yield 'A673',groups,['AC','CF','FI'],np.array(xs),np.array(ys),dict(source_hash=digest(src/'raw/dr_A673.rds'),rna_hash=digest(src/'raw/expr_data_lab.rds'),input_profile='author RNA, log1p CPM; functional measurements normalized as in archived A673 protocol',full_dose_axis=False,actions=d.acts)

def paired(x):
    # Root mean squared error across all unordered pairs, analytically.
    center=x-x.mean(-1,keepdims=True)
    return np.sqrt(2*x.shape[-1]/(x.shape[-1]-1)*np.mean(center**2,axis=-1))

def fitlin(x, y, penalty):
    k=x@x.T/x.shape[1]
    return (x.T/x.shape[1])@np.linalg.solve(k+np.eye(len(k))*penalty,y)

def core(x,y,tr,te,weights):
    # Estimate within-stage axes independently from the held pair.
    centered=x[tr]-x[tr].mean(0,keepdims=True)
    sel=np.argsort(np.mean(centered**2,axis=(0,1)),kind='stable')[-P:]
    scale=np.maximum(.3,np.sqrt(np.mean(centered[:,:,sel]**2,axis=(0,1))))
    xmean=x[tr][:,:,sel].mean(0)
    z=(x[:,:,sel]-xmean)/scale
    ym=y[tr].mean(0)
    yy=y[tr]-ym
    T=fitlin(z[tr,:-1].reshape(-1,P),z[tr,1:].reshape(-1,P),.5)
    W=fitlin(z[tr,1:].reshape(-1,P),yy.reshape(-1,y.shape[-1]),.5)
    start_direct=fitlin(np.tile(z[tr,:1],(1,y.shape[1],1)).reshape(-1,P),yy.reshape(-1,y.shape[-1]),.5)
    # Fix coordinates receiving a new measurement before the fold is scored.
    obs=np.sort(np.random.default_rng(410).choice(P,16,replace=False))
    innovations=(z[tr,1:]-z[tr,:-1]@T).reshape(-1,P)
    C=fitlin(innovations[:,obs],innovations,.5)
    def correct(prior,target,conditional):
        innovation=target[:,obs]-prior[:,obs]
        est=prior+innovation@C if conditional else prior.copy()
        est[:,obs]=target[:,obs]
        return est
    prior=z[te,0];path=z[te,0];lagged=z[te,0]
    result={};states={}
    for s in range(y.shape[1]):
        real=z[te,s+1]
        closed=lagged@T
        prior=prior@T
        local=z[te,s]@T
        # Swap only first-to-current change relative to each lineage's initial state.
        swap_pred=z[te,0]+(prior-z[te,0])[::-1]
        swap_real=z[te,0]+(real-z[te,0])[::-1]
        common_delta=z[te,0]
        variants={'open':prior,'common_update':common_delta,'swap_predicted':swap_pred,
                  'measured':real,'swap_measured':swap_real,'partial':correct(prior,real,False),
                  'filter':correct(prior,real,True),'previous_measured_only':local,
                  'previous_partial_only':closed}
        lagged=correct(closed,real,True)
        pred={k:ym[s]+v@W for k,v in variants.items()}
        pred.update(common=np.broadcast_to(ym[s],pred['open'].shape),direct64=ym[s]+z[te,0]@start_direct)
        for k,v in pred.items():result.setdefault(k,[]).append(v)
        for k,v in variants.items():states.setdefault(k,[]).append(v)
    weights.update(sel=sel,scale=scale,xmean=xmean,T=T,W=W,C=C,obs=obs,ym=ym,tr=tr,te=te,D=start_direct)
    return ({k:np.stack(v,1) for k,v in result.items()}, {k:np.stack(v,1) for k,v in states.items()},sel,obs)

def kernel_pred(X,Y,tr,te,alpha,rbf,weights=None):
    # One independent, regularized direct endpoint map per stage, mean plus residual.
    mu=X[tr].mean(0);s=np.maximum(.3,X[tr].std(0))
    u=(X[tr]-mu)/s;v=(X[te]-mu)/s
    a=u@u.T/u.shape[1];b=v@u.T/u.shape[1]
    norm=max(1e-4,np.mean(a.diagonal()))
    if rbf:
        d=a.diagonal()[:,None]+a.diagonal()[None,:]-2*a
        e=(v*v).mean(1)[:,None]+a.diagonal()[None,:]-2*b
        a=np.exp(-np.maximum(0,d)/(2*norm)); b=np.exp(-np.maximum(0,e)/(2*norm))
    else:a=a/norm;b=b/norm
    c=np.linalg.solve(a+alpha*np.eye(len(a)),Y[tr]-Y[tr].mean(0))
    if weights is not None:weights.update(c=c,u=u,s=s,mu=mu,norm=norm,ym=Y[tr].mean(0),alpha=alpha,rbf=rbf)
    return Y[tr].mean(0)+b@c

def heads(x,y,tr,te,sel,obs,weights):
    # Direct endpoints on full RNA, with matched access to all, none, or 16 observed midpoint genes.
    output={}
    def features(name,s):
        if name=='direct_start':return x[:,0]
        return np.c_[x[:,0],x[:,s+1,sel[obs]] if name=='direct_partial' else x[:,s+1]]
    for name in ('direct_start','direct_partial','direct_measured'):
        grid=[(r,a) for r in (False,True) for a in (1.,.1,10.)]
        dev=[]
        for r,alpha in grid:
            loss=[]
            for val in tr:
                train=tr[tr!=val]
                # Panel chosen in outer training can be considered transductive for inner selection;
                # targets are never used to select the panel.
                for s in range(y.shape[1]):
                    pred=kernel_pred(features(name,s),y[:,s],train,[val],alpha,r)
                    loss.append(paired(pred-y[[val],s]).item())
            dev.append(np.mean(loss))
        r,alpha=grid[np.argmin(dev)]
        pred=[]
        for s in range(y.shape[1]):
            dic={};pred.append(kernel_pred(features(name,s),y[:,s],tr,te,alpha,r,dic))
            weights.update({f'{name}_{s}_{k}':v for k,v in dic.items()})
        output[name]=np.stack(pred,axis=1)
    return output

def main():
    summary={}
    for name,groups,tags,x,reps,meta in panels():
        assert np.isfinite(x).all() and np.isfinite(reps).all()
        y=reps.mean(-1); ng,ns,na=y.shape
        result={};R=[];sresult={}
        for f,(i,j) in enumerate(combinations(range(ng),2)):
            te=np.array([i,j]); tr=np.setdiff1d(np.arange(ng),te); w={}
            p,states,sel,obs=core(x,y,tr,te,w)
            d=heads(x,y,tr,te,sel,obs,w);p.update(d)
            if f==0:
                alt=y.copy();alt[te]=np.random.default_rng(81).normal(0,100,(2,ns,na))
                c2,_,s2,o2=core(x,alt,tr,te,{})
                c2.update(heads(x,alt,tr,te,s2,o2,{}))
                assert all(np.array_equal(c2[k],p[k]) for k in p)
            np.savez_compressed(OUT/f'{name}_weights_{f}.npz',**w)
            for k,v in p.items():result.setdefault(k,[]).append(v)
            for k,v in states.items():sresult.setdefault(k,[]).append(v)
            R.append(te)
        rows=np.array(R)
        pred={k:np.stack(v) for k,v in result.items()}
        true=y[rows]; rr=reps[rows]
        top=rr.argmax(-2);unique=np.all((rr==rr.max(-2,keepdims=True)).sum(-2)==1,axis=-1)
        stable=(top==top[...,:1]).all(-1)&unique
        opposite=stable[:,0]&stable[:,1]&(top[:,0,:,0]!=top[:,1,:,0])
        report={}
        for k,p in pred.items():
            e=paired(p-true); chosen=p.argmax(-1); utility=np.take_along_axis(true,chosen[...,None],axis=-1)[...,0]
            regret=true.max(-1)-utility
            strict=[];both=[]
            for f,s in zip(*np.where(opposite)):
                a,b=top[f,:,s,0]
                strict.append(bool(p[f,0,s,a]>p[f,0,s,b] and p[f,1,s,b]>p[f,1,s,a]))
                both.append(bool(chosen[f,0,s]==a and chosen[f,1,s]==b))
            between=paired((p[:,0]-p[:,1])-(true[:,0]-true[:,1]))
            report[k]=dict(pair_rmse=float(e.mean()),differential_pair_rmse=float(between.mean()),menu_regret=float(regret.mean()),
                strict_flip=int(sum(strict)),both_menus=int(sum(both)),by_stage_pair=dict(zip(tags,e.mean((0,1)).tolist())),
                by_stage_regret=dict(zip(tags,regret.mean((0,1)).tolist())),
                by_line_regret={str(g):float(regret[rows==l].mean()) for l,g in enumerate(groups)})
        summary[name]=dict(groups=groups.tolist(),stages=tags,unique_menus=ng*ns,actions=na,
            technical_replicates=reps.shape[-1],folds=len(R),stage_matched_stable_opposites=int(opposite.sum()),
            stable_opposites_by_stage=dict(zip(tags,opposite.sum(0).tolist())),
            exact_common_starts=int(sum(np.array_equal(x[i,0],x[j,0]) for i,j in combinations(range(ng),2))),
            metrics=report,held_labels_replaced_without_prediction_change=True,source=meta)
        np.savez_compressed(OUT/f'{name}_predictions.npz',**pred,**{'state_'+k:np.stack(v) for k,v in sresult.items()},
            groups=groups,rows=rows,measured_utility=y,reps=reps,stable_opposite=opposite)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2))
    for n,d in summary.items():print(n,d['groups'],d['stage_matched_stable_opposites'],[(k,round(r['pair_rmse'],4),round(r['menu_regret'],4)) for k,r in d['metrics'].items()])
if __name__=='__main__':main()
