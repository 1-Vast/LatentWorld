"""Validation-selected direct forecasts. Tuning sees only training and validation outcomes."""
import numpy as np

from ustat_fit import macro


def forecast(first,second,query):
    """No query labels or future measurements are used here."""
    train,val=first,second
    n,m=len(train.unit),len(val.unit)
    source=np.concatenate([v.origin.numpy().astype(float) for v in (train,val,query)])
    schedule=np.concatenate([v.u.schedule.numpy().astype(float) for v in (train,val,query)])
    # Extract one copy of each ordered U1,U2,U3,U4 tensor from the packed Gram.
    def features(x):
        start=x.u.start.numpy()
        return np.concatenate([start[:,:,0],start[:,:,5:,:].reshape(len(start),start.shape[1],-1)],2)
    moments=np.concatenate([features(v) for v in (train,val,query)]).reshape(len(source),-1).astype(float)
    y=train.rna.numpy().astype(float)
    yv=val.rna.numpy().astype(float)
    predictions={}
    choice=[]
    params=[.0001,.001,.01,.1,1.,10.,100.]

    def normalize(x):
        diff=x-x[:n].mean(0)
        scale=np.sqrt(np.square(diff[:n]).sum()/n)
        return diff/scale if scale>1.e-10 else np.zeros_like(diff)

    def err(p,t):
        return macro(np.sqrt(np.square(p[:m]-yv[:,t]).mean(-1)),val.unit)

    def record(name,pred):
        predictions.setdefault(name,[]).append(pred[m:])

    sx,sm=normalize(source),normalize(moments)
    for t in range(schedule.shape[1]):
        best=(np.inf,None,None)
        candidates={'mean':np.broadcast_to(y[:,t].mean(0),source[n:].shape),
                    'mean_change':source[n:]+(y[:,t]-source[:n]).mean(0),
                    'origin':source[n:]}
        for name,pred in candidates.items():
            record(name,pred)
            if err(pred,t)<best[0]:
                best=(err(pred,t),name,pred)
        a=normalize(schedule[:,:t+1].reshape(len(source),-1))
        for family,z in [('action',a),('linear',np.column_stack((sx,a))),
                         ('moments',np.column_stack((sm,a))),('rbf',np.column_stack((sx,a)))]:
            k=z@z[:n].T
            if family=='rbf':
                norm=np.square(z).sum(1)
                k=np.exp(-.5*np.maximum(norm[:,None]+norm[None,:n]-2*k,0.))
            # Center with training statistics also for the nonlinear kernel.
            k-=k[:n].mean(0)
            k-=k.mean(1)[:,None]
            e,u=np.linalg.eigh(k[:n])
            test=k[n:]@u
            for relative in (False,True):
                outcome=y[:,t]-source[:n] if relative else y[:,t]
                mu=outcome.mean(0)
                coef=u.T@(outcome-mu)
                local=(np.inf,None,None)
                for lam in params:
                    p=mu+test@(coef/(np.maximum(e,0)+lam)[:,None])
                    if relative:
                        p+=source[n:]
                    score=err(p,t)
                    if score<local[0]:
                        local=(score,lam,p)
                name='ridge_'+family+('_delta' if relative else '')
                record(name,local[2])
                if local[0]<best[0]:
                    best=(local[0],name,local[2])
                choice.append(dict(time=t+1,family=name,alpha=local[1],validation=local[0]))
        choice.append(dict(time=t+1,family='tuned',selected=best[1],validation=best[0]))
        record('tuned',best[2])
    return {k:np.stack(v,1) for k,v in predictions.items()},choice
