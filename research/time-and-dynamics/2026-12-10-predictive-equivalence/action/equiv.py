"""Budget-matched two-dimensional predictive versus reconstruction state experiment."""
import sys, json, hashlib, importlib.util
from pathlib import Path
from itertools import combinations
import numpy as np
BASE=Path('/root/autodl-tmp')
OUT=Path(sys.argv[1]).resolve();OUT.mkdir(parents=True,exist_ok=True)
old=BASE/'lcw_route1_state12_20261210/action'
spec=importlib.util.spec_from_file_location('data_archive',old/'run.py')
archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
MODES=('rna','functional','shuffled','teacher')
GRID=(.1,1.,10.)
def matrix(a,i):
    return a[i].reshape(-1,a.shape[-1])
def center(a):
    return a-a.mean(-1,keepdims=True)
def ridge(X,Y,penalty):
    return (X.T@np.linalg.solve(X@X.T+penalty*X.shape[1]*np.eye(len(X)),Y))
def basis(x,y,train,actions,mode):
    dif=x[train]-x[train].mean(0)
    chosen=np.argsort((dif*dif).mean((0,1)),kind='stable')[-64:]
    mu=x[train][:,:,chosen].mean(0); scale=np.maximum(.3,dif[:,:,chosen].std((0,1)))
    X=(x[:,:,chosen]-mu)/scale
    ym=y[train].mean(0); utility=center((y-ym)[:,:,actions])
    middle=X[:,1:];tr=matrix(middle,train)
    if mode=='rna': M=tr.T
    elif mode=='teacher':
        if len(train)<3:raise ValueError('teacher needs at least three training origins')
        label=[]
        for g in train:
            sub=train[train!=g]
            xm=x[sub][:,1:,chosen].mean(0)
            xx=(x[:,1:,chosen]-xm)/scale
            tt=matrix(xx,sub)
            yy=center((y-y[sub].mean(0))[:,:,actions])
            W=ridge(tt,matrix(yy,sub),1.)
            label.append(xx[g]@W+y[sub].mean(0)[:,actions])
        label=center(np.stack(label));label-=label.mean(0)
        M=tr.T@label.reshape(-1,label.shape[-1])
    else:
        target=utility[train if mode=='functional' else np.roll(train,1)]
        M=tr.T@target.reshape(-1,target.shape[-1])
    axis,s,_=np.linalg.svd(M,full_matrices=False)
    if len(s)<2 or s[1]<max(s[0]*1.e-10,1.e-12):raise ValueError('rank collapsed')
    u=axis[:,:2]
    state=X@u
    zscale=np.maximum(state[train].std((0,1)),.001)
    state=state/zscale
    return state,dict(genes=chosen,xmean=mu,xscale=scale,axis=u,zscale=zscale,sv=s[:3])

def fit(x,y,tr,te,actions,mode,a):
    state,weights=basis(x,y,tr,actions,mode)
    mid=state[:,1:];ym=y[tr].mean(0)
    T=ridge(matrix(state[:,:-1],tr),matrix(mid,tr),a)
    W=ridge(matrix(mid,tr),matrix(y-ym,tr),a)
    weights.update(T=T,W=W,ym=ym,train=tr,held=te,penalty=a,contrast_drugs=actions)
    rolled=[];z=state[te,0]
    for _ in range(mid.shape[1]):
        z=z@T;rolled.append(z)
    z=np.stack(rolled,1); init=state[te,:1]
    skip=np.broadcast_to(init,z.shape)
    variants={'open':z,'skip':skip,'measured':mid[te]}
    if len(te)==2:
        variants.update(swap=init+(z-init)[::-1],swap_measured=init+(mid[te]-init)[::-1])
    pred={k:ym+v@W for k,v in variants.items()}
    return pred, weights

def metrics(p,y,reps,rows,selection):
    pred=p[...,selection];truth=y[rows][...,selection]
    errors=pred-truth
    pair=archive.paired(errors)
    between=archive.paired(errors[:,0]-errors[:,1])
    choice=pred.argmax(-1)
    regret=truth.max(-1)-np.take_along_axis(truth,choice[...,None],-1)[...,0]
    a,b=np.triu_indices(len(selection),1)
    left=pred[:,0]-pred[:,1];right=truth[:,0]-truth[:,1]
    directions=np.sign(left[...,a]-left[...,b]); target=np.sign(right[...,a]-right[...,b])
    ok=target!=0
    signacc=float(((directions==target)[ok].sum()+.5*(directions[ok]==0).sum())/ok.sum())
    rr=reps[rows][:,:,:,selection]
    top=rr.argmax(-2); stable=((rr.max(-2,keepdims=True)==rr).sum(-2)==1).all(-1)&(top==top[...,0,None]).all(-1)
    opposite=stable[:,0]&stable[:,1]&(top[:,0,:,0]!=top[:,1,:,0]);flip=0;both=0
    for f,s in zip(*np.where(opposite)):
        ia,ib=top[f,:,s,0]
        flip+=int((pred[f,0,s,ia]>pred[f,0,s,ib]) and (pred[f,1,s,ib]>pred[f,1,s,ia]))
        both+=int(choice[f,0,s]==ia and choice[f,1,s]==ib)
    return {'pair_rmse':float(pair.mean()),'between_rmse':float(between.mean()),
            'regret':float(regret.mean()),'sign_accuracy_half_tie':signacc,
            'strict_pair':flip,'strict_menu':both,'opposite':int(opposite.sum()),
            'regret_by_line':{str(g):float(regret[rows==g].mean()) for g in np.unique(rows)}}

def main():
    result={}
    for name,ids,stages,x,rep,info in archive.panels():
        y=rep.mean(-1);n,ns,A=y.shape;allact=np.arange(A)
        order=sorted(allact,key=lambda a:hashlib.sha256(info['actions'][a].encode()).digest())
        held=np.sort(order[:max(2,A//3)]);used=np.setdiff1d(allact,held)
        prev=np.load(old/'results'/f'{name}_predictions.npz')
        rows=prev['rows']; outputs={};picks={}
        modes=MODES if n>=5 else MODES[:3]
        for f,te in enumerate(rows):
            tr=np.setdiff1d(np.arange(n),te)
            for m in modes:
                vals=[]; inner_ok=len(tr)>=4
                for a in GRID:
                    errs=[]
                    if inner_ok:
                        for g in tr:
                            cand,_=fit(x,y,tr[tr!=g],np.array([g]),used,m,a)
                            errs.append(archive.paired((cand['open']-y[[g]])[:,:,used]).mean())
                    vals.append(float(np.mean(errs)) if errs else 0.)
                chosen=GRID[int(np.argmin(vals))] if inner_ok else 1.
                picks.setdefault(m,[]).append(dict(regularization=chosen,calibrated=bool(inner_ok),losses=vals))
                for fit_kind,reg in [('fixed',1.),('validated',chosen)]:
                    p,wt=fit(x,y,tr,te,used,m,reg)
                    if f==0:
                        yy=y.copy(); yy[te]=np.random.default_rng(15).normal(size=yy[te].shape)
                        p2,_=fit(x,yy,tr,te,used,m,reg)
                        assert all(np.array_equal(v,p2[k]) for k,v in p.items())
                        yy=y.copy();yy[:,:,held]=np.random.default_rng(37).normal(size=yy[:,:,held].shape)
                        p2,w2=fit(x,yy,tr,te,used,m,reg)
                        np.testing.assert_array_equal(wt['axis'],w2['axis'])
                    np.savez_compressed(OUT/f'{name}_{f}_{m}_{fit_kind}.npz',**wt)
                    for v,a in p.items():outputs.setdefault(m+'/'+fit_kind+'/'+v,[]).append(a)
        arr={k:np.stack(v) for k,v in outputs.items()}
        for k in ('common','direct_start','direct_measured','open','measured'):arr['previous/'+k]=prev[k]
        report={}
        for k,pred in arr.items():
            report[k]={}
            for tag,aa in [('full',allact),('held_actions',held)]:
                m=metrics(pred,y,rep,rows,aa)
                c=prev['common'][...,aa].argmax(-1);p=pred[...,aa].argmax(-1)
                m['unchanged_common']=int((p==c).sum());m['decisions']=int(c.size)
                if '/open' in k and not k.startswith('previous'):
                    for v in ('skip','swap'):
                        q=arr[k[:-4]+v][...,aa].argmax(-1)
                        m['unchanged_'+v]=int((p==q).sum())
                report[k][tag]=m
        np.savez_compressed(OUT/(name+'_full.npz'),**arr,groups=ids,rows=rows,used=used,held=held)
        result[name]=dict(lineages=ids.tolist(),actions=A,stages=stages,query_drugs=[info['actions'][i] for i in held],
                          folds=len(rows),fold_choices=picks,source=info,results=report)
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
