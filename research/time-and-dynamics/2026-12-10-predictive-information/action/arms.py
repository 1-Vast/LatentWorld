"""Matched cold-lineage information/readout ablation. Full particle arrays reside only at server."""
import hashlib,sys,json,importlib.util
from itertools import combinations
from pathlib import Path
import numpy as np
ROOT=Path('/root/autodl-tmp/lcw_route1_state12_20261210/action')
spec=importlib.util.spec_from_file_location('identity_archive',ROOT/'run.py')
archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
OUT=Path(sys.argv[1]).resolve();OUT.mkdir(parents=True,exist_ok=True)
ALPHAS=(.1,.5,2.); ARMS='ABCDEF'
def center(x):return x-x.mean(-1,keepdims=True)
def generator(x,tr):
    mu=x[tr].mean(0);d=x[tr]-mu
    sel=np.argsort(np.mean(d*d,(0,1)),kind='stable')[-64:]
    scale=np.maximum(.3,np.sqrt(np.mean(d[:,:,sel]**2,(0,1))))
    z=d[:,:,sel]/scale
    T=archive.fitlin(z[:,:-1].reshape(-1,64),z[:,1:].reshape(-1,64),.5)
    return dict(mu=mu,sel=sel,sd=scale,T=T)
def rolled(model,x,query):
    sel,mu,sd,T=(model[k] for k in ('sel','mu','sd','T'))
    z=(x[0,sel]-mu[0,sel])/sd
    positions={a:b for b,a in enumerate(sel)}
    applicable=[(i,positions[v]) for i,v in enumerate(query) if v in positions]
    qs=[];stamp=mu[1:,query].copy()
    for stage,row in enumerate(stamp):
        z=z@T
        for i,b in applicable:row[i]+=z[b]*sd[b]
        qs.append(row)
    return np.stack(qs)
def pack(x,tr,te,model_cache):
    def from_tr(idx):
        tag=tuple(idx)
        if tag not in model_cache:model_cache[tag]=generator(x,idx)
        return model_cache[tag]
    m=from_tr(tr);sel=m['sel'];mu=m['mu'];sd=m['sd']
    h=(x[:,0,sel]-mu[0,sel])/sd
    mid=(x[:,1:,sel]-mu[1:,sel])/sd
    pred=np.empty((len(x),mid.shape[1],len(sel)));pred[:]=np.nan;counts=[]
    for i in tr:
        inner=from_tr(tr[tr!=i])
        pred[i]=(rolled(inner,x[i],sel)-mu[1:,sel])/sd
        counts.append(len(set(sel)&set(inner['sel'])))
    for i in te:
        pred[i]=(rolled(m,x[i],sel)-mu[1:,sel])/sd
    return (h,mid,pred),m,counts
def design(f,arm,stage,origins,donors):
    h,mid,p=f
    if arm=='A':x=np.zeros_like(h[origins]);z=x
    elif arm=='B':x=z=h[origins]
    elif arm=='C':x=z=mid[origins,stage]
    elif arm=='D':x=h[origins];z=mid[origins,stage]
    elif arm=='E':x=h[origins];z=mid[donors,stage]
    elif arm=='F':x=h[origins];z=p[origins,stage]
    elif arm=='wrong_delta':x=h[origins];z=x+mid[donors,stage]-h[donors]
    return np.c_[x,z]/np.sqrt(128.)
def train_pairs(tr,arm):
    if arm!='E':return tr,tr
    idx=np.array([(a,b) for a in tr for b in tr if a!=b])
    return idx.T
def evaluators(feature,y,tr,te,alpha,arm,also=False):
    n,s,A=y.shape;res={};coef=[];ym=y[tr].mean(0)
    src,source_don=train_pairs(tr,arm)
    inputs=[arm]
    if also and arm=='D':inputs+=['F','E','wrong_delta']
    if also and arm=='F':inputs+=['D']
    # Training-origin donors are only used at inner validation; outer tests exchange the held pair.
    testpairs=np.array([(i,j) for i in te for j in (te[te!=i] if len(te)>1 else tr)])
    a,b=testpairs.T
    for stage in range(s):
        X=design(feature,arm,stage,src,source_don)
        T=center(y[src,stage]-ym[stage]);m=X.mean(0);X=X-m
        K=X@X.T
        scale=max(1e-8,np.mean(K.diagonal()))
        penalty=alpha*scale*len(X)/len(tr)
        W=X.T@np.linalg.solve(K+penalty*np.eye(len(X)),T)
        coef.append(dict(m=m,W=W,ym=ym[stage],scale=scale))
        for target in inputs:
            vals=ym[stage]+(design(feature,target,stage,a,b)-m)@W
            res.setdefault(target,[]).append(vals)
    return {k:np.stack(v,1) for k,v in res.items()},a,b,coef
def choose(x,y,tr,arm,cache,chla):
    if not chla or arm=='A':return .5,[]
    losses=np.zeros(3)
    for i in tr:
        if isinstance(cache,dict):mk=cache
        u=tr[tr!=i];feat,_,_=pack(x,u,np.array([i]),cache)
        for j,alpha in enumerate(ALPHAS):
            rr,a,_,_=evaluators(feat,y,u,np.array([i]),alpha,arm)
            losses[j]+=np.square(center(rr[arm]-y[a])).mean()/len(tr)
    return ALPHAS[np.argmin(losses)],losses.tolist()
def scores(p,y,reps,rows):
    truth=y[rows];e=center(p-truth);ch=p.argmax(-1)
    regret=truth.max(-1)-np.take_along_axis(truth,ch[...,None],-1)[...,0]
    top=reps[rows].argmax(-2)
    uq=(reps[rows]==reps[rows].max(-2,keepdims=True)).sum(-2)==1
    stable=uq.all(-1)&(top==top[...,0,None]).all(-1)
    opp=stable[:,0]&stable[:,1]&(top[:,0,:,0]!=top[:,1,:,0])
    nstage=y.shape[1]
    def one(ix):
        strict=best=0
        for f,s in zip(*np.where(opp)):
            if s not in ix:continue
            x,z=top[f,:,s,0];strict+=int(p[f,0,s,x]>p[f,0,s,z] and p[f,1,s,z]>p[f,1,s,x]);best+=int(ch[f,0,s]==x and ch[f,1,s]==z)
        return dict(mse=float((e[:,:,ix]**2).mean()),regret=float(regret[:,:,ix].mean()),strict=strict,strict_full=best,opposites=int(opp[:,ix].sum()),decisions=int(ch[:,:,ix].size))
    return {'all':one(np.arange(nstage)),**{str(s+1):one([s]) for s in range(nstage)}}
def improvements(p,y,rows):
    result={}
    for base,after in [('B','D'),('E','D'),('B','F'),('B','C'),('D_as_F','D'),('D_as_E','D')]:
        key=after+'-vs-'+base;resid=center(y[rows]-p[base]);corr=center(p[after]-p[base])
        tmp={}
        for s in ['all',1,2,3]:
            ix=np.arange(y.shape[1]) if s=='all' else [s-1]
            r=resid[:,:,ix];b=corr[:,:,ix]; energy=float((b*b).mean());cross=float(2*(r*b).mean());diff=float((r*r-(r-b)**2).mean())
            assert abs(diff-(cross-energy))<1.e-9
            initial=(r*r).mean(axis=(-1,-2));final=((r-b)**2).mean(axis=(-1,-2))
            per_origin={str(z):float((initial-final)[rows==z].mean()) for z in np.unique(rows)}
            tmp[str(s)]=dict(gain=diff,twice_residual_product=cross,energy=energy,
                             same_menu=int((p[base][:,:,ix].argmax(-1)==p[after][:,:,ix].argmax(-1)).sum()),
                             gain_by_origin_index=per_origin)
        result[key]=tmp
    return result
def main():
    summary={}
    for name,ids,tags,x,reps,meta in archive.panels():
        y=reps.mean(-1); rows=np.array(list(combinations(range(len(x)),2))); fits={}; picks=[];panelOverlap=[];checks=[]
        dup={}
        for stage in range(x.shape[1]):
            dup[str(stage)]=int(sum(np.array_equal(x[i,stage],x[j,stage]) for i,j in rows))
        for f,te in enumerate(rows):
            tr=np.setdiff1d(np.arange(len(x)),te);cache={};feat,m,counts=pack(x,tr,te,cache)
            with np.load(ROOT/'results'/f'{name}_weights_{f}.npz') as w:
                assert np.array_equal(m['sel'],w['sel']) and np.allclose(m['sd'],w['scale']) and np.allclose(m['T'],w['T'])
            panelOverlap.extend(counts);ww={};lock={}
            for arm in ARMS:
                alpha,dev=choose(x,y,tr,arm,cache,name=='CHLA9')
                lock[arm]=dict(alpha=alpha,dev=dev)
                for kind,reg in [('primary',alpha),('fixed',.5)]:
                    res,a,b,co=evaluators(feat,y,tr,te,reg,arm,True)
                    assert np.array_equal(a,te) and np.array_equal(b,te[::-1])
                    for k,v in res.items():
                        label=arm if k==arm else arm+'_as_'+k
                        fits.setdefault(kind+'/'+label,[]).append(v)
                    for stage,dic in enumerate(co):
                        for key,v in dic.items():ww[f'{kind}_{arm}_{stage}_{key}']=v
            if f==0:
                yy=y.copy();yy[te]=np.random.default_rng(402).normal(size=yy[te].shape)
                for arm in ARMS:
                    a0,_=choose(x,yy,tr,arm,cache,name=='CHLA9')
                    assert a0==lock[arm]['alpha']
                    rv,*_=evaluators(feat,yy,tr,te,a0,arm)
                    checks.append(float(abs(fits['primary/'+arm][-1]-rv[arm]).max()))
            picks.append(lock)
            np.savez_compressed(OUT/f'{name}_{f}_weights.npz',**ww,sel=m['sel'],T=m['T'],std=m['sd'],train=tr,test=te,stage_mean=m['mu'][:,m['sel']],x0=feat[0],mid=feat[1],pred_oof=feat[2])
        p={k:np.stack(v) for k,v in fits.items()};metrics={k:scores(v,y,reps,rows) for k,v in p.items()}
        gains={mode:improvements({k:v for name2,v in p.items() for m2,k in [name2.split('/')] if mode==m2},y,rows) for mode in ('primary','fixed')}
        # Information ceiling with in-sample stage-common oracle across identical recorded starting observations.
        summary[name]=dict(lineages=ids.tolist(),stages=tags,decisions=int(y.shape[0]*y.shape[1]),actions=y.shape[-1],
               technical=reps.shape[-1],folds=len(rows),exact_equal_origin_pairs=dup,
               training_oof_panel_common_axis_count_range=[min(panelOverlap),max(panelOverlap)],checks=checks,metrics=metrics,
               contrasts=gains,fold_choices=picks,source=meta)
        archive_info=np.load(ROOT/'results'/f'{name}_predictions.npz')
        assert np.array_equal(archive_info['rows'],rows) and np.array_equal(archive_info['measured_utility'],y)
        np.savez_compressed(OUT/(name+'_predictions.npz'),**p,rows=rows,truth=y,technical=reps,lineages=ids)
    (OUT/'summary.json').write_text(json.dumps(summary,indent=1))
if __name__=='__main__':main()
