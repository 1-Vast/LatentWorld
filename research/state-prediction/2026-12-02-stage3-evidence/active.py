"""Ten sequential, numerically active updates per question with validation-only blend acceptance."""
from core import *
import early
import second
import functional
import pandas as pd

def select(tag, y, v, qs, base, proposer, loss):
    current=base.copy()
    trace=[]; held={}; devout={'base':base.copy()}; wstate={}
    for j,(spec,weight) in enumerate(qs,1):
        model,candidate=proposer(spec,v)
        trial=(1-weight)*current + weight*candidate
        activity=float(np.max(abs(trial-current)))
        assert activity>1e-9, (tag,j,spec)
        old,new=float(loss(y,current)),float(loss(y,trial))
        ok=new<old-1e-10
        trace.append(dict(round=j,components=spec,weight=weight,activity=activity,prior=old,loss=new,accept=ok))
        devout['r%d'%j]=trial
        wstate['r%d'%j]=model
        if ok:current=trial
    np.savez_compressed(ROOT/'predictions'/(tag+'-active-dev.npz'),**devout,y=y)
    save_model(tag+'-active-dev',wstate)
    return trace

def apply(tag,y,base,trace,fn,targets):
    p=base.copy(); state={'initial':base.copy()}; pw={}
    for j,row in enumerate(trace,1):
        if row['accept']:
            w,v=fn(row['components'],targets); a=row['weight'];p=(1-a)*p+a*v
            state['r%d'%j]=p.copy();pw['r%d'%j]=w
    save_model(tag+'-active-final',pw)
    return p

def molecular(y,p):return err(p,y).mean()

def do_a():
    d=np.load(ROOT/'inputs/eval-panel.npz'); ids,x,count=[d[k] for k in ('clone','x','count')]
    fold=folds(ids,5)
    ok=(count[:,[0,1,2]]>0).all(1);late=(count[:,[0,1,2,3,4]]>0).all(1)
    y=x[:,1]-x[:,2]; ey=x[:,3]-x[:,4]
    qs=[([rank,pen,com,ind,sq],mix) for rank,pen,com,ind,sq,mix in [
       (4,4,.8,.1,0,.5),(8,4,1,.5,0,.25),(16,1,.95,1,0,.25),(2,12,1,.3,0,.5),(8,2,.9,.7,1,.3),
       (24,6,1,1,0,.25),(4,16,.85,.5,1,.6),(12,2,1,.6,1,.35),(32,12,.98,.3,0,.5),(6,8,.95,.22,0,.5)]]
    trace=[]; rows=[]; tails=[]
    for f in range(5):
        tr=np.flatnonzero(ok&(fold!=f)&(fold!=(f+1)%5)); dv=np.flatnonzero(ok&(fold==(f+1)%5)); te=np.flatnonzero(ok&(fold==f))
        def generate(t):
            def fn(s,test):
                rank,pen,com,ind,sq=s
                w=early.train(x[t,0],y[t],dict(rank=rank,ridge=pen,common=com,individual=ind,square=sq))
                return w,early.forecast(w,x[test,0])
            return fn
        base=lambda t,n:np.tile(y[t].mean(0),(n,1))
        log=select('A%d'%f,y[dv],dv,qs,base(tr,len(dv)),generate(tr),molecular);trace.append(log)
        tt=np.r_[tr,dv]
        p=apply('A%d'%f,y[te],base(tt,len(te)),log,generate(tt),te)
        rows.append((ids[te],y[te],p,base(tt,len(te))))
        ix=np.where(late&(fold==f))[0]
        pair=(count[:,[1,2,3,4]]>0).all(1)&(fold!=f)
        teach=fit(y[pair],ey[pair],4)
        loc=np.array([np.flatnonzero(te==i)[0] for i in ix],dtype=int)
        mid=p[loc]
        tails.append(dict(ids=ids[ix],y=ey[ix],pred=pred(teach,mid),pred_swap=pred(teach,np.roll(mid,1,axis=0)),
                          restart=pred(teach,y[ix]),real_swap=pred(teach,np.roll(y[ix],1,axis=0)),
                          valid=np.full(len(ix),len(ix)>1),mid=mid,real_mid=y[ix]))
    i,y,p,b=[np.concatenate(k) for k in zip(*rows)]
    np.savez_compressed(ROOT/'predictions/A-active.npz',ids=i,y=y,p=p,base=b)
    z={k:np.concatenate([t[k] for t in tails]) for k in tails[0]}
    np.savez_compressed(ROOT/'predictions/A-active-tail.npz',**z)
    return dict(trace=trace,stats=paired(y,p,b),tail={k:float(err(z[k][z['valid']],z['y'][z['valid']]).mean()) for k in ('pred','pred_swap','restart','real_swap')})

def paired(y,p,b):
    dif=(err(p,y)-err(b,y)).reshape(len(y),-1).mean(1)
    boot=np.random.default_rng(1923).choice(dif,(3000,len(y)),replace=True).mean(1)
    return dict(n=len(y),selected=float(err(p,y).mean()),common=float(err(b,y).mean()),
                better=int((dif < -1e-10).sum()),ties=int((np.abs(dif)<=1e-10).sum()),ci=np.percentile(boot,[2.5,97.5]).tolist())

def do_b():
    d=np.load(ARC/'donors.npz')
    names=np.unique(d['donor']); cohort=np.array([int(n.startswith('C')) for n in names])
    fold=np.zeros(len(names),int)
    for g in (0,1):
        ix=np.flatnonzero(cohort==g);fold[ix]=folds(names[ix],3)
    def vals(a):
        return np.stack([d['x'][(d['donor']==n)&(d['action']==a)][0] for n in names]).astype(float)
    xv=vals('No Tx');yall=np.stack([vals(a) for a in second.ACTIONS],1)
    qs=[(v,.5) for v in [[3,.85,.25],[2,1,.25],[3,1,.5],[1,.9,.25],[2,.9,.6],[3,.95,.15],[3,1,.8],[2,.75,.15],[3,.98,.35],[1,1,.8]]]
    logs=[]; rows=[]
    for f in range(3):
        tr=np.flatnonzero(fold==(f+2)%3);dv=np.flatnonzero(fold==(f+1)%3);te=np.flatnonzero(fold==f)
        panel=np.argsort(-xv[tr].var(0),kind='stable')[:256]
        y=yall[:,:,panel];dy=second.diff(y)
        def generate(t):
            def fn(s,test):
                w=second.fit_actions(y[t],cohort[t],dict(zip(('rank','common','cohort'),s)))
                return w,second.assess(w,cohort[test])
            return fn
        def base(t,n):return np.tile(dy[t].mean(0),(n,1,1))
        log=select('B%d'%f,dy[dv],dv,qs,base(tr,len(dv)),generate(tr),molecular);logs.append(log)
        tt=np.r_[tr,dv]; b=base(tt,len(te));p=apply('B%d'%f,dy[te],b,log,generate(tt),te)
        rows.append((names[te],dy[te],p,b))
    i,y,p,b=[np.concatenate(k) for k in zip(*rows)]
    np.savez_compressed(ROOT/'predictions/B-active.npz',ids=i,y=y,p=p,base=b)
    return dict(trace=logs,stats=paired(y,p,b))

def do_c():
    panels={k:pd.read_csv(ROOT/'inputs'/(k+'.csv')) for k in ('fac','pdo')}
    qs=[(s,.5) for s in [[1,0,0,0,0,4],[0,1,0,0,0,4],[1,1,0,0,0,2],[1,0,1,0,0,1],
                           [1,1,0,0,1,4],[1,0,0,1,0,4],[1,1,1,0,0,8],[1,1,0,1,1,12],[1,0,1,1,0,2],[1,1,1,1,1,16]]]
    scores={};combined=[]
    for k,tab in panels.items():
        tr=tab[tab.gen==0];dv=tab[tab.gen==1];tt=tab[tab.gen<=1]
        def generate(t):
            def fn(s,query):
                dom,rows=query
                w=functional.model(t,k,dict(zip(('time','order','curve','balance','interaction','ridge'),s)))
                return w,functional.output(w,rows,dom)
            return fn
        initial=np.full(len(dv),tr.cv.mean());loss=lambda y,p:functional.metric(y,p)['contrast']
        log=select('C-'+k,dv.cv.to_numpy(),(k,dv),qs,initial,generate(tr),loss)
        scores[k]=dict(trace=log,eval={})
        for dom,vals in panels.items():
            hold=vals[vals.gen>=2].copy()
            hold['p']=apply('C-'+k+'-to-'+dom,hold.cv.to_numpy(),np.full(len(hold),tt.cv.mean()),log,generate(tt),(dom,hold))
            hold['train_system']=k;hold['system']=dom;combined.append(hold)
            for g,t in hold.groupby('gen'):
                scores[k]['eval'][dom+str(g)]=functional.metric(t.cv.to_numpy(),t.p.to_numpy())
    pd.concat(combined,ignore_index=True).to_csv(ROOT/'predictions/C-active.csv',index=False)
    return scores

if __name__=='__main__':
    dump('active',dict(A=do_a(),B=do_b(),C=do_c()))
