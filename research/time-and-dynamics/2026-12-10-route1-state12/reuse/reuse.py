"""Reference trajectory and contracting interval map from observed snapshots."""
from pathlib import Path
import json
import sys
import numpy as np

LEVELS=(.1,.3,.5,.7,.9)
ALPHAS=(.0003,.003,.03,.3)
RATES=np.r_[0.,np.geomspace(1/6000,1/6,38)]

def load(path,panel,readout):
    with np.load(path) as f:
        a={k:f[k] for k in ('split','background_id','group_id','trajectory_id','step_index','source_time_hours','elapsed_hours','source_id','target_id')}
        assert f['source_observed'][:,panel].all() and f['target_observed'][:,panel].all()
        a['reader_mask']=f['target_observed'][:,readout].all(0)
        for side in ('source','target'):
            arr=f[side+'_x']
            mask=f[side+'_valid']
            a[side]=np.stack([np.quantile(v[m][:,panel],LEVELS,axis=0).T.flatten() for v,m in zip(arr,mask)])
            if side=='target':
                a['response']=np.stack([v[m][:,readout].mean(0) for v,m in zip(arr,mask)])
    return a

def windows(a,depth):
    z=[]
    for tid in np.unique(a['trajectory_id']):
        ix=np.where(a['trajectory_id']==tid)[0]
        ix=ix[np.argsort(a['step_index'][ix])]
        assert np.array_equal(a['target_id'][ix[:-1]],a['source_id'][ix[1:]])
        z.extend(ix[k:k+depth] for k in range(len(ix)-depth+1))
    return np.asarray(z,dtype=int).reshape(-1,depth)

def balance(g):
    w=np.array([1/(g==v).sum() for v in g])
    return w/w.sum()

def metric(p,y,g,mask=None):
    if mask is not None:
        p,y=p[:,mask],y[:,mask]
    return from_errors(np.sqrt(((p-y)**2).mean(1)),g)

def from_errors(e,g):
    by={str(v):float(e[g==v].mean()) for v in np.unique(g)}
    return {'mean':float(np.mean(list(by.values()))),'groups':by}

def get_ref(a,mask):
    nodes={}
    for i in np.flatnonzero(mask):
        for name,t in [('source',a['source_time_hours'][i]),('target',a['source_time_hours'][i]+a['elapsed_hours'][i])]:
            nodes[(a[name+'_id'][i],t)]=(a['group_id'][i],a[name][i])
    times=np.unique([k[1] for k in nodes])
    vals=[]
    for t in times:
        gg,xx=zip(*[v for k,v in nodes.items() if k[1]==t]); vals.append(balance(np.array(gg))@np.array(xx))
    return times,np.array(vals)

def mu(ref,t):
    times,vals=ref
    return np.stack([np.interp(t,times,v) for v in vals.T],axis=-1)

def ridge(x,t,h,y,g,alpha):
    w=balance(g);mean=w@x;std=np.maximum(np.sqrt(w@((x-mean)**2)),.15)
    def design(z,time,dt):
        return np.c_[np.ones(len(z)),np.log1p(time/24),np.log1p(dt/24),(z-mean)/std/np.sqrt(x.shape[-1])]
    z=design(x,t,h)
    coef=np.linalg.solve((z.T*w)@z+alpha*np.eye(z.shape[1]), (z.T*w)@y)
    return (lambda new,time,dt: design(new,time,dt)@coef),(mean,std,coef)

def main():
    data,external,out=sys.argv[1:];out=Path(out);out.mkdir(exist_ok=True,parents=True)
    with np.load(data) as f:
        train=f['split']=='train';shared=np.flatnonzero((f['source_observed'][train]&f['target_observed'][train]).all(0))
        panel=np.sort(np.random.default_rng(406).choice(shared,32,replace=False))
        readout=np.sort(np.random.default_rng(1701).choice(np.setdiff1d(shared,panel),32,replace=False))
    a=load(data,panel,readout); b=load(external,panel,readout); sources=sorted(set(a['background_id']))
    refs={};weights={'panel':panel,'readout':readout};scores={};saved={};selection={};clocks={}
    for c in sources:
        tr=(a['split']=='train')&(a['background_id']==c)
        refs[c]=get_ref(a,tr);times,curves=refs[c]
        weights[c+'_time']=times;weights[c+'_ref']=curves
    # For each gene fit one shared hourly decay rate across quantiles, stages and studies.
    losses=np.zeros((len(RATES),32))
    for c in sources:
        tr=(a['split']=='train')&(a['background_id']==c)
        t,h=a['source_time_hours'][tr],a['elapsed_hours'][tr]
        start=a['source'][tr]-mu(refs[c],t);end=a['target'][tr]-mu(refs[c],t+h)
        w=balance(a['group_id'][tr])
        for k,r in enumerate(RATES):
            losses[k]+=w@((end-np.exp(-r*h[:,None])*start)**2).reshape(-1,32,5).mean(2)/len(sources)
    rates=np.repeat(RATES[np.argmin(losses,axis=0)],5)
    weights['rates']=rates;weights['fit_losses']=losses
    def step(z,t,h,c):
        return mu(refs[c],t+h)+np.exp(-h[:,None]*rates)*(z-mu(refs[c],t))
    for c in sources:
        tr=(a['split']=='train')&(a['background_id']==c)
        starts=np.unique(a['source_time_hours'][tr])
        trt,trh=a['source_time_hours'][tr],a['elapsed_hours'][tr]
        weights[c+'_start_stages']=starts
        phase_scale=np.maximum(a['source'][tr].std(0),.15)
        def estimate(x):
            e=(((x[:,None]-mu(refs[c],starts)[None])/phase_scale)**2).mean(2)
            return starts[e.argmin(1)]
        def fit_head(depth,reader):
            win=windows(a,depth)
            paths=win[(a['background_id'][win[:,0]]==c)&(a['split'][win[:,0]]=='train')]
            valid=win[(a['background_id'][win[:,0]]==c)&(a['split'][win[:,0]]=='val')]
            if not len(paths) or not len(valid):return None
            def io(w):
                i,j=w[:,0],w[:,-1];x=a['source'][i];t=a['source_time_hours'][i];h=a['elapsed_hours'][w].sum(1)
                target=a['response'][j] if reader else a['target'][j]-x
                return x,t,h,target,a['group_id'][i]
            x,t,h,y,g=io(paths);vx,vt,vh,vy,vg=io(valid)
            options=[]
            for alpha in ALPHAS:
                fn,params=ridge(x,t,h,y,g,alpha)
                options.append((metric(fn(vx,vt,vh),vy,vg)['mean'],alpha,fn,params))
            loss,alpha,fn,pars=min(options,key=lambda row:row[0]); tag=f'{c}_{depth}_{reader}'
            selection[tag]={'alpha':alpha,'validation_rmse':loss}
            for i,p in enumerate(pars):weights[tag+str(i)]=p
            return fn
        heads={(d,r):fit_head(d,r) for d in (1,2,3) for r in (True,False)}
        for src,q in [(c,a)]+([('HUES8',b)] if c=='Cuomo' else []):
            mm=(q['split']=='test')&((q['background_id']==c) if q is a else True)
            t,h=q['source_time_hours'][mm],q['elapsed_hours'][mm]; gg=q['group_id'][mm]
            predicted_stage=estimate(q['source'][mm])
            probs={}; modes=[]
            for hh in h:
                labels,n=np.unique(trt[trh==hh],return_counts=True)
                modes.append(labels[n.argmax()] if len(n) else -1)
            clocks[src]=dict(reader_genes=int(q['reader_mask'].sum()),rna_acc=from_errors((predicted_stage==t).astype(float),gg),duration_mode_acc=from_errors((np.array(modes)==t).astype(float),gg),duration_only_support={str(int(hours)):np.unique(trt[trh==hours]).tolist() for hours in np.unique(trh)})
            for d in (1,2,3):
                win=windows(q,d); win=win[mm[win[:,0]]]
                if not len(win) or heads[d,False] is None:continue
                i,j=win[:,0],win[:,-1];x=q['source'][i];t=q['source_time_hours'][i];h=q['elapsed_hours'][win].sum(1);g=q['group_id'][i]
                y=q['target'][j];yr=q['response'][j];mask=q['reader_mask']
                key=f'{src}_{d}';table={};scores[key]=table;saved[key+'_windows']=win
                def save(name,p,target,obs=None):
                    table[name]=metric(p,target,g,obs);saved[key+'_'+name]=p
                save('persist',x,y)
                z=x.copy();clock=t.copy(); mids=[]
                for col in win.T:
                    dt=q['elapsed_hours'][col]
                    z=step(z,clock,dt,c);mids.append(z);clock+=dt
                save('shared',z,y)
                table['quantile_cross_fraction']=float((np.diff(z.reshape(-1,32,5),axis=-1)<-1e-9).mean())
                table['composition_linf']=float(np.abs(z-step(x,t,h,c)).max())
                save('common',x+mu(refs[c],t+h)-mu(refs[c],t),y)
                save('direct',x+heads[d,False](x,t,h),y)
                save('direct_reader',heads[d,True](x,t,h),yr,mask)
                save('rna_stage',step(x,estimate(x),h,c),y)
                # Ignore start-stage input, retaining the known interval. Learn training conditional mean change.
                train_w=windows(a,d);train_w=train_w[tr[train_w[:,0]]]; allh=a['elapsed_hours'][train_w].sum(1)
                mean_d=[]
                for hh in h:
                    tw=train_w[allh==hh]
                    mean_d.append(balance(a['group_id'][tw[:,0]])@(a['target'][tw[:,-1]]-a['source'][tw[:,0]]))
                save('duration_only_common',x+np.stack(mean_d),y)
                for k in range(1,d):
                    m,rem=win[:,k],d-k; u=q['source_time_hours'][m];dt=h-(u-t); own=mids[k-1]
                    neutral=x+mu(refs[c],u)-mu(refs[c],t); delt=own-neutral
                    fn=heads[rem,True]
                    for name,state in [('own',own),('skip',neutral),('measured',q['source'][m])]:
                        save(f'k{k}_reader_{name}',fn(state,u,dt),yr,mask)
                        save(f'k{k}_continue_{name}',step(state,u,dt,c),y)
                    for kind in ('reader','continue'):
                        errs=[]
                        for n in range(len(x)):
                            others=np.flatnonzero((g!=g[n])&(t==t[n])&(u==u[n])&(dt==dt[n]))
                            assert len(others)
                            state=neutral[n]+delt[others]; tm=np.full(len(others),u[n]);hh=np.full(len(others),dt[n])
                            p=fn(state,tm,hh) if kind=='reader' else step(state,tm,hh,c)
                            truth=yr[n] if kind=='reader' else y[n]
                            err=p-truth
                            if kind=='reader':err=err[:,mask]
                            errs.append(np.sqrt((err**2).mean(1)).mean());saved[key+f'_k{k}_{kind}_swap_{n}']=p
                        table[f'k{k}_{kind}_swap']=from_errors(np.array(errs),g)
                table['counts']={'groups':len(set(g)),'windows':len(g)}
    np.savez_compressed(out/'predictions.npz',**saved);np.savez_compressed(out/'weights.npz',**weights)
    (out/'summary.json').write_text(json.dumps({'scores':scores,'clock':clocks,'validation':selection,'hour_rates':rates[::5].tolist()},indent=1))
    print({k:(round(v['shared']['mean'],5),round(v['direct']['mean'],5)) for k,v in scores.items()})

if __name__=='__main__':main()
