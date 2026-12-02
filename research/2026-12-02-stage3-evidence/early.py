"""Predict the acquired D4 arm difference, then test what that coordinate carries to D6."""
from core import *

def inputs(x, cfg, basis):
    mean, axes = basis
    u = (x-mean) @ axes[:cfg['rank']].T
    if cfg['square']:
        u=np.hstack((u, u**2))
    return u


def train(x, y, c):
    mu=x.mean(0)
    _,_,axes=np.linalg.svd(x-mu,full_matrices=False)
    basis=(mu,axes)
    read=fit(inputs(x,c,basis),y,c['ridge'])
    return c,basis,read


def forecast(model,x):
    c,b,read=model
    return c['common']*read[1]+c['individual']*(pred(read,inputs(x,c,b))-read[1])


def main():
    d=np.load(ROOT/'inputs/eval-panel.npz')
    x,count,ids=[d[k] for k in ('x','count','clone')]
    groups=folds(ids,5)
    d2=count[:,0]>0
    mid=(count[:,[1,2]]>0).all(1)
    end=(count[:,[3,4]]>0).all(1)
    m=x[:,1]-x[:,2]
    e=x[:,3]-x[:,4]
    cfg=dict(rank=4,ridge=4,common=0.,individual=0.,square=False)
    changes=[('common',1.),('common',.75),('individual',.25),('rank',8),('ridge',1.),('rank',16),('square',True),('individual',.5),('ridge',12.),('common',.9)]
    records, curves, checks=[],[],[]
    for f in range(5):
        tr=(groups!=f)&(groups!=(f+1)%5)
        va=groups==(f+1)%5
        te=groups==f
        it,iv,ie=[np.flatnonzero(s&d2&mid) for s in (tr,va,te)]
        def dev(c):
            model=train(x[it,0],m[it],c)
            out=forecast(model,x[iv,0])
            return model,out,err(out,m[iv]).mean()
        selected,steps=choose("A%d"%f,cfg,changes,dev)
        curves.append(steps)
        alltr=np.r_[it,iv]
        model=train(x[alltr,0],m[alltr],selected)
        direct=fit(x[alltr,0],m[alltr],4)
        out=forecast(model,x[ie,0])
        avg=np.tile(m[alltr].mean(0),(len(ie),1))
        src=x[ie,0]
        pp=dict(ids=ids[ie],fold=np.full(len(ie),f),y=m[ie],zero=0*out,mean=avg,selected=out,direct=pred(direct,src))
        ck=(groups!=f)&mid&end
        root=(groups!=f)&d2&end
        ix=np.flatnonzero(te&d2&mid&end)
        teacher=fit(m[ck],e[ck],4)
        direct6=fit(x[root,0],e[root],4)
        est=forecast(model,x[ix,0])
        swap= (np.roll(np.arange(len(ix)),1) if len(ix)>1 else np.zeros(len(ix),int))
        # Within-fold swap needs a distinct eligible clone. Drop singleton folds for the swap statistic.
        tail=dict(ids=ids[ix],fold=np.full(len(ix),f),y=e[ix],mid=est,true_mid=m[ix],direct=pred(direct6,x[ix,0]),
                  selected=pred(teacher,est),restart=pred(teacher,m[ix]),mean=np.tile(e[ck].mean(0),(len(ix),1)),wrong=pred(teacher,est[swap]),
                  swap_valid=np.full(len(ix),len(ix)>1))
        records.append(pp);checks.append(tail)
        save_model("A%d-final"%f,(model,direct,teacher,direct6,it,iv,ie,ix,np.where(ck)[0],np.where(root)[0]))
    summary=dict(trace=curves,selection=json.loads((ROOT/'inputs/eval-panel.json').read_text()))
    for key,bag in [('d4',records),('d6',checks)]:
        result={k:np.concatenate([s[k] for s in bag]) for k in bag[0]}
        np.savez_compressed(ROOT/'predictions'/('A-'+key+'.npz'),**result)
        primary=result['y']
        metrics={k:float(err(v,primary).mean()) for k,v in result.items() if k in ('zero','mean','selected','direct','restart')}
        diff=err(result['selected'],primary)-err(result['mean'],primary)
        boot=np.random.default_rng(362).choice(diff,(3000,len(diff)),replace=True).mean(1)
        metrics.update(n=len(primary),better=int((diff<0).sum()),ci=np.percentile(boot,[2.5,97.5]).tolist())
        if key=='d6':
            valid=result['swap_valid']
            metrics['swap_n']=int(valid.sum())
            for k in ('selected','wrong'):
                metrics['swap_'+k]=float(err(result[k][valid],primary[valid]).mean())
        summary[key]=metrics
    dump('A',summary)

if __name__=='__main__':main()
