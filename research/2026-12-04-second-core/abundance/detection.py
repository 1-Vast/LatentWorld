"""With future counts collapsed to detection/no-detection, compare identical marginal probabilities."""
import sys,json
from pathlib import Path
import numpy as np
from model import Study


def tables(st,tr,te):
    q=(st.n[:,1:]>0).astype(int);shape=q[:,0]*2+q[:,1]
    X=st.dx[np.ix_(te,tr)]
    dist=st.dc[np.ix_(te,tr)]+6*X/max(1e-8,np.median(st.dx[np.ix_(tr,tr)]))
    results=[]
    for k in (16,64,256,10000):
        k=min(k,len(tr));ix=np.argpartition(dist,k-1,axis=1)[:,:k];v=np.take_along_axis(dist,ix,axis=1)
        w=np.exp(-(v-v.min(1,keepdims=True))/np.maximum(.25,v.max(1,keepdims=True)-v.min(1,keepdims=True)))
        f=np.eye(4)[shape[tr][ix]]
        local=((w[:,:,None]*f).sum(1)+3*(np.bincount(shape[tr],minlength=4)+.5)/(len(tr)+2)+.25)/(w.sum(1)[:,None]+4)
        a=local[:,2:].sum(1);b=local[:,[1,3]].sum(1);ind=np.stack([(1-a)*(1-b),(1-a)*b,a*(1-b),a*b],1)
        p=local[:,3];results.append((ind,local,a,b))
    train=np.bincount(shape[tr],minlength=4)+.5
    train=train/train.sum();a=train[2:].sum();b=train[[1,3]].sum()
    return results,float(np.clip((train[3]-a*b)/(min(a,b)-a*b),0,.99))


def pred(rec,lam,mode,n):
    ind,local,a,b=rec
    if mode=='emp':out=(1-lam)*ind+lam*local
    else:
        d=lam*(np.minimum(a,b)-a*b);out=ind+d[:,None]*np.array([1,-1,-1,1])
    assert np.all(out>0) and np.max(abs(out.sum(1)-1))<1e-6
    return out


def run(name):
    st=Study(name+'.npz');y=st.n[:,1:]>0;truth=y[:,0].astype(int)*2+y[:,1];rows=np.arange(len(st.u))
    models=['ind','train shared','emp'];cfg={'ind':[(i,0) for i in range(4)],'train shared':[(i,c) for i in range(4) for c in [0,.5,1]],'emp':[(i,c) for i in range(4) for c in [0,.5,1]]}
    vals={k:np.zeros((len(rows),4)) for k in models+['matched independent']};sels=[]
    for f in np.unique(st.f):
        tr=rows[st.f!=f];te=rows[st.f==f];v={k:np.zeros(len(cfg[k])) for k in models}
        for i in np.unique(st.f[tr]):
            a=tr[st.f[tr]!=i];b=tr[st.f[tr]==i];r,d=tables(st,a,b)
            for k in models:
                for j,(w,c) in enumerate(cfg[k]):
                    p=pred(r[w],c*(d if k=='train shared' else 1),'emp' if k=='emp' else 'frac',len(b))
                    v[k][j]-=np.log(p[np.arange(len(b)),truth[b]]).mean()
        r,d=tables(st,tr,te);sel={k:cfg[k][v[k].argmin()] for k in models};sels.append(sel)
        for k,(w,c) in sel.items():
            vals[k][te]=pred(r[w],c*(d if k=='train shared' else 1),'emp' if k=='emp' else 'frac',len(te))
        vals['matched independent'][te]=r[sel['train shared'][0]][0]
    grp=st.b if st.external else st.u
    def avg(s):return float(np.mean([s[grp==g].mean() for g in set(grp)]))
    info={}
    for k,z in vals.items():
        j=-np.log(z[rows,truth]);p1=z[:,2:].sum(1);p2=z[:,[1,3]].sum(1);blind=-np.log(np.where(y[:,1],p2,1-p2))
        observed=j+np.log(np.where(y[:,0],p1,1-p1))
        info[k]=dict(joint=avg(j),blind_terminal=avg(blind),observed_mid_terminal=avg(observed),
                     per_experiment_joint={str(g):float(j[grp==g].mean()) for g in set(grp)} if st.external else None)
    Path(name+'-detection.json').write_text(json.dumps(dict(scores=info,selected=sels),indent=2))
    np.savez_compressed(name+'-detection-pred.npz',truth=truth,**vals);print(name,info,flush=True)


if __name__=='__main__':
    for k in sys.argv[1:]:run(k)
