"""Fit a first-stage forecast and capacity-matched utility directions; freeze before calibration."""
from pathlib import Path
import pickle
import numpy as np
from data import strong_lung

def center(v):return v-v.mean(axis=-1,keepdims=True)
def norm(z):return np.sqrt(np.mean(z*z,axis=-1))
def ridge(x,y,reg=1):
    k=x@x.T
    return x.T@np.linalg.solve(k+np.eye(len(x))*max(float(np.trace(k)/len(k))*reg,1e-7),y)

def learn(z,menus,base,scale,mode):
    dims=(z.shape[1],base.shape[1]);w=np.zeros(dims);mom=w.copy();var=w.copy()
    for t in range(1,121):
        grad=.25*w
        for h,g in enumerate(menus):
            for act,y in g:
                p=(base[h,act]/scale)+(z[h]@w)[act]
                obs=y/scale; diff=center(p-obs)
                a=int(np.argmax(obs));j=int(np.argmax(obs[a]-obs+2*(p-p[a])))
                spo=np.zeros(len(act));spo[j]+=2;spo[a]-=2
                if mode=='mse':d=2*diff/len(act)
                elif mode=='spo':d=spo
                else:d=.35*2*diff/len(act)+.65*spo
                grad[:,act]+=np.outer(z[h],d)/(len(menus)*len(g))
        mom=.9*mom+.1*grad;var=.99*var+.01*grad**2
        w-=.035*(mom/(1-.9**t))/(np.sqrt(var/(1-.99**t))+1e-8)
    return center(w)

def make(d,tr,te,base_override=None):
    tr=np.asarray(tr);te=np.asarray(te);D=d.middle-d.start
    # All feature selection, scaling and projected directions are fitted from training histories.
    score=np.var(D[tr],axis=0)+np.var(d.start[tr],axis=0)
    cols=np.argsort(-score,kind='stable')[:128]
    x=d.start[:,cols];delta=D[:,cols];scale_x=np.maximum(np.vstack((x[tr],x[tr]+delta[tr])).std(0),.15)
    x=x/scale_x;delta=delta/scale_x
    meanx=[];meand=[];base=[]
    for i in range(len(x)):
        hist=tr[d.prefix[tr]==d.prefix[i]]
        if not len(hist):hist=tr
        group=tr[d.context[tr]==d.context[i]]
        if not len(group):group=tr
        meanx.append(x[hist].mean(0));meand.append(delta[hist].mean(0))
        base.append(d.y[group].mean(0) if base_override is None else base_override)
    meanx=np.stack(meanx);meand=np.stack(meand);base=np.stack(base)
    xc=x-meanx
    fcoef=ridge(xc[tr],(delta-meand)[tr]);forecast=meand+xc@fcoef
    mid=x+delta;cm=np.zeros_like(mid);cs=np.zeros_like(x)
    for i in range(len(x)):
        group=tr[d.context[tr]==d.context[i]]
        if not len(group):group=tr
        cm[i]=mid[group].mean(0);cs[i]=x[group].mean(0)
    z=mid-cm
    _,sv,v=np.linalg.svd(z[tr],full_matrices=False);dim=max(1,min(2,int((sv>1e-7).sum())))
    proj=v[:dim].T/np.maximum(sv[:dim]/np.sqrt(len(tr)),.15)
    zr=z@proj; scale=max(float(np.sqrt(np.mean(center(d.y[tr])**2))),1e-7)
    heads={mode:learn(zr[tr],[d.menus[i] for i in tr],base[tr],scale,mode) for mode in ['mse','spo','mixed']}
    # All first-stage protocol information is available to the direct comparator.
    cat=d.prefix[:,None]==np.unique(d.prefix[tr])[None,:]
    dx=np.column_stack((x-cs,cat.astype(float)*np.sqrt(x.shape[1])))
    dx-=dx[tr].mean(0);direc=ridge(dx[tr],center(d.y[tr]-base[tr]))
    read_direct=dx@direc
    oof_direct=np.zeros_like(d.y[tr])
    for person in np.unique(d.ids[tr]):
        va=d.ids[tr]==person;kept=tr[~va]
        if not len(kept):continue
        for h in np.flatnonzero(va):
            i=tr[h];same=kept[d.context[kept]==d.context[i]]
            if not len(same):same=kept
            mu=dx[kept].mean(0);by=d.y[same].mean(0)
            coef=ridge(dx[kept]-mu,center(d.y[kept]-d.y[kept].mean(0)))
            oof_direct[h]=by+(dx[i]-mu)@coef-base[i]
    supplement=learn(zr[tr],[d.menus[i] for i in tr],base[tr]+oof_direct,scale,'mse')
    resid=center(d.y[tr]-base[tr]);basis=np.linalg.svd(resid,full_matrices=False)[2][0]
    power=np.mean((resid@basis)**2);rest=resid-np.outer(resid@basis,basis)
    if hasattr(d,'rep') or hasattr(d,'all_doses'):
        rr=d.rep[tr] if hasattr(d,'rep') else d.all_doses[tr,3,:,:]
        # Preserve correlated action noise within each replicate. Missing measurements use zero weight for the row.
        good=np.isfinite(rr).all((1,2))
        noise=np.transpose(rr[good],(0,2,1))
        if len(noise):
            noise=center(noise-noise.mean(1,keepdims=True))
            nrep=noise.shape[1];v1=np.mean((noise@basis)**2)/(nrep-1)
            orth=noise-(noise@basis)[...,None]*basis
            v2=np.mean(orth**2)/(nrep-1)
        else:v1,v2=power,np.mean(rest**2)
    else:
        # No technical repeats: an explicitly conservative noise proxy, not a measured replicate variance.
        err=resid-center((zr[tr]@heads['mse'])*scale)
        v1=np.mean((err@basis)**2);v2=np.mean((err-(err@basis)[:,None]*basis)**2)
    gains=np.clip([1-v1/max(power,1e-10),1-v2/max(np.mean(rest**2),1e-10)],0,1)
    def direction(h,displacement,tag):
        latent=(x[h]+displacement-cm[h])@proj
        result={k:center(latent@w)*scale for k,w in heads.items()}
        r=result['mse'];axis=np.dot(r,basis)*basis
        result['two_axes']=gains[0]*axis+gains[1]*(r-axis)
        result['direct']=read_direct[h]
        result['direct_plus']=read_direct[h]+center(latent@supplement)*scale
        return result,float(norm(latent))
    rows=[]
    for h in te:
        others=te[(d.context[te]==d.context[h])&(d.prefix[te]==d.prefix[h])&(d.ids[te]!=d.ids[h])]
        for mi,(act,y) in enumerate(d.menus[h]):
            rec=dict(id=str(d.ids[h]),stage=str(d.prefix[h]),menu=mi,row=int(h),acts=act,y=y,b=base[h,act],scale=scale)
            for name,dis in [('forecast',forecast[h]),('measured',delta[h]),('average',meand[h])]:
                vals,dist=direction(h,dis,name);rec[name]=({k:v[act] for k,v in vals.items()},dist)
            for name,dis in [('forecast',forecast),('measured',delta)]:
                for variant in ['swap','whole']:
                    swaps=[]
                    for j in others:
                        v=dis[j]+(x[j]-x[h] if variant=='whole' else 0)
                        vals,dist=direction(h,v,variant);swaps.append(({k:v[act] for k,v in vals.items()},dist))
                    rec[name+'_'+variant]=swaps
            rows.append(rec)
    weights=dict(cols=cols,scale_x=scale_x,tr=tr,te=te,forecast_coef=fcoef,direct_coef=direc,
                 proj=proj,heads=heads,supplement=supplement,base=base[te],scale=scale,basis=basis,gains=gains,
                 query_center=cm[te],origin_center=cs[te],first_origin=meanx[te],first_delta=meand[te],direct_center=np.column_stack((x-cs,cat.astype(float)*np.sqrt(x.shape[1])))[tr].mean(0))
    return rows,weights

