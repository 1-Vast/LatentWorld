"""GG-LDP ablations with protected source groups and nested real static samples."""
from pathlib import Path
from functools import lru_cache
import json,sys,itertools
import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree
from scipy.stats import rankdata


LEVEL=np.array([.1,.3,.5,.7,.9]); DATA='/root/autodl-tmp/lcw_stage1b_routes_20261210/large/temporal/edges.npz'
EXTERNAL='/root/autodl-tmp/lcw_stage1b_twenty_20261210/external/hues8_edges.npz'
BASE=dict(n=4096,k=64,m=48,r=8,metric='raw',mode='local',kn=1,mix=.5,gain=.5,context=0.,sub=1,conf=0.,alpha=.03,reference=True)
rng=np.random.default_rng(903); rot=np.linalg.qr(rng.normal(size=(32,32)))[0];projection=np.linalg.qr(rng.normal(size=(32,32)))[0][:,:16]
def weights(groups):
    w=np.array([1/(groups==v).sum() for v in groups]);return w/w.sum()
def q(x):return np.quantile(x,LEVEL,axis=0).T.ravel()
def lift(z,d):
    ranks=(rankdata(z,axis=0)-.5)/len(z)
    return np.column_stack([np.interp(ranks[:,i],LEVEL,v) for i,v in enumerate(d.reshape(-1,5))])
def data(path,panel):
    with np.load(path) as f:
        a={k:f[k] for k in ['split','background_id','group_id','source_time_hours','elapsed_hours','step_index','trajectory_id','source_id','target_id']}
        for side in ('source','target'):
            assert f[side+'_observed'][:,panel].all()
            a[side]=[v[m] for v,m in zip(f[side+'_x'][:,:,panel],f[side+'_valid'])]
            a[side+'q']=np.stack(list(map(q,a[side])))
    return a
def windows(a,c,d,role):
    win=[]
    for seq in np.unique(a['trajectory_id'][(a['background_id']==c)&(a['split']==role)]):
        ids=np.where(a['trajectory_id']==seq)[0];ids=ids[np.argsort(a['step_index'][ids])]
        assert np.array_equal(a['target_id'][ids[:-1]],a['source_id'][ids[1:]])
        win.extend([ids[i:i+d] for i in range(len(ids)-d+1)])
    return np.asarray(win,int).reshape(-1,d)
def score(pred,target,g):
    e=np.sqrt(np.mean((pred-target)**2,axis=1));by={str(c):float(e[g==c].mean()) for c in np.unique(g)}
    return {'mean':float(np.mean(list(by.values()))),'groups':by}

def build():
    file=np.load('static/pool.npz');global pool,a,ext,cohorts,stage,models,atlasweights,ctx
    pool=file['x'].astype(float);a=data(DATA,file['panel']);ext=data(EXTERNAL,file['panel']);cohorts=sorted(set(a['background_id']));stage={};models={};atlasweights={};ctx={}
    for c in cohorts:
        ids=np.flatnonzero((a['split']=='train')&(a['background_id']==c)); clouds={}
        for i in ids:
            for side in ('source','target'):
                clouds[a[side+'_id'][i]]=a[side][i]
        same=np.vstack(list(clouds.values()));ctx[c]=same[np.random.default_rng(803).permutation(len(same))]
        stage[c]={}
        for role in ('train','val','test'):
            for dep in (1,2,3):stage[c,role,dep]=windows(a,c,dep,role)
    for d in (1,2,3):stage['HUES8','test',d]=windows(ext,'HUES8_S5',d,'test')

@lru_cache(None)
def fit(c,d,alpha,ref_mode,subset=1.):
    w=stage[c,'train',d]
    if len(w)==0:return
    if subset<1:
        gr=np.unique(a['group_id'][w[:,0]]);gr=np.random.default_rng(832).permutation(gr)
        w=w[np.isin(a['group_id'][w[:,0]],gr[:max(2,round(len(gr)*subset))])]
    i,j=w[:,0],w[:,-1];g=weights(a['group_id'][i]);x=a['sourceq'][i];y=a['targetq'][j];t=a['source_time_hours'][i];h=a['elapsed_hours'][w].sum(1)
    mu0={};diff={}
    for tt in np.unique(t):
        keep=t==tt;ww=g[keep]/g[keep].sum();mu0[tt]=ww@x[keep];diff[tt]=ww@(y[keep]-x[keep])
    mean=g@x;sd=np.maximum(np.sqrt(g@(x-mean)**2),.15);X=np.c_[np.ones(len(t)),np.log1p(t/24),np.log1p(h/24),(x-mean)/sd/np.sqrt(160)]
    Y=y-x-np.stack([diff[v] for v in t]) if ref_mode else y-x
    b=np.linalg.solve((X.T*g)@X+alpha*np.eye(X.shape[1]),(X.T*g)@Y)
    tag=f'{c}_{d}_{alpha}_{ref_mode}_{subset}'
    for key,val in [('w',b),('mu',mean),('sd',sd),('times',np.array(list(diff))),('ref',np.stack(list(diff.values()))),('rows',w)]:models[tag+key]=val
    return mean,sd,b,diff

@lru_cache(None)
def atlas(c,n,k,m,metric,frac):
    N=min(n,len(pool));ns=int(round(N*frac));rr=ctx[c] if frac==1 else np.r_[pool[:N-ns],ctx[c][:ns]]
    if frac==1:rr=rr[:N]
    scale=rr.std(0).clip(.25) if metric=='std' else np.ones(32)
    def coord(x):
        z=x/scale
        if metric=='cos':z=z/np.maximum(1e-4,np.linalg.norm(z,axis=1,keepdims=True))
        return z
    rng=np.random.default_rng(901)
    ix=rng.choice(len(rr),min(m,len(rr)),replace=False);anchors=rr[ix];rrs=coord(rr);centers=coord(anchors)
    # Build each local basis from true expression; distances may be standardized independently.
    bases=[];eig=[];radii=[]
    for u in centers:
        dist=np.sum((rrs-u)**2,axis=1);nb=np.argpartition(dist,min(k,len(rr))-1)[:min(k,len(rr))]
        v=rr[nb]-rr[nb].mean(0);e,B=np.linalg.eigh(v.T@v/max(1,len(v)));bases.append(B[:,::-1]);eig.append(e[::-1].clip(0));radii.append(max(float(np.sqrt(dist[nb].max())),.1))
    v=rr-rr.mean(0);ge,gb=np.linalg.eigh(v.T@v/len(v));wrong=np.roll(rng.permutation(len(centers)),1);wrong=(np.arange(len(centers))+1)%len(centers) # deterministic derangement
    b=np.stack(bases);eig=np.stack(eig);radii=np.array(radii)
    tag=f'{c}_{n}_{k}_{m}_{metric}_{frac}'
    for key,val in [('axes',b.astype('f4')),('anchor',anchors),('scale',scale),('radius',radii),('global',gb),('eig',eig)]:atlasweights[tag+key]=val
    return cKDTree(centers),coord,b,eig,radii,gb[:,::-1],wrong

def correction(c,z,u,cfg,form):
    base=cfg['gain']; radius=cfg['r'];p=cfg['mix']
    if form=='nogeo' or cfg['mode']=='iso':return base*u
    if form=='trace':return (base+p*(1-base)*radius/32)*u
    mode=cfg['mode'] if form=='own' else form
    tree,coord,axes,eigs,radii,G,wrong=atlas(c,cfg['n'],cfg['k'],cfg['m'],cfg['metric'],cfg['context'])
    kn=cfg['kn'];distance,id=tree.query(coord(z),k=kn)
    if kn==1:distance=distance[:,None];id=id[:,None]
    conf=cfg['conf'];w=1/(distance+.1);w=w/w.sum(1,keepdims=True)
    v=np.zeros_like(u)
    for j in range(kn):
        ids=id[:,j];pick=wrong[ids] if mode=='wrong' else ids
        B=axes[pick,:,:radius] if mode!='global' else np.broadcast_to(G[:,:radius],(len(z),32,radius))
        if mode=='rotate':B=rot@B
        signs=np.einsum('ndr,nd->nr',B,u)
        reliability=(1/(1+(distance[:,j]/radii[ids])**2))**conf
        if mode=='eig':signs*=eigs[ids,:radius]/np.maximum(eigs[ids,:1],1e-9)
        v+=w[:,j,None]*reliability[:,None]*np.einsum('ndr,nr->nd',B,signs)
    return base*u+p*(1-base)*v

def predict(c,z,t,h,model,cfg,form='own'):
    mean,sd,b,refs=model;regular=cfg['reference'];st=q(z)
    features=np.r_[1.,np.log1p(t/24),np.log1p(h/24),(st-mean)/sd/np.sqrt(160)]
    default=refs[t] if regular else np.zeros_like(st)
    drift=lift(z,default);u=lift(z,features@b)
    sub=cfg['sub']
    for _ in range(sub):
        z=np.maximum(z+(drift+correction(c,z,u,cfg,form))/sub,0)
    return z

def evaluate(cfg,typ,role='val',depth=2,source=None,dest=None,form='own',audit=None,subset=1.):
    qdata=ext if dest=='HUES8' else a;c=source;w=stage[dest or c,role,depth]
    if not len(w):return None,None
    model=fit(c,depth if typ=='direct' else 1,cfg['alpha'],cfg['reference'],subset)
    if model is None:return None,None
    x=qdata['source'];target=qdata['targetq'][w[:,-1]];g=qdata['group_id'][w[:,0]]
    t=qdata['source_time_hours'];h=qdata['elapsed_hours']
    if typ=='direct':
        preds=[]
        for pth in w:
            i=pth[0];z=x[i];mean,sd,b,refs=model
            f=np.r_[1.,np.log1p(t[i]/24),np.log1p(h[pth].sum()/24),(q(z)-mean)/sd/np.sqrt(160)]
            y=q(z)+(refs[t[i]] if cfg['reference'] else 0)+cfg['gain']*(f@b)
            preds.append(np.maximum(np.sort(y.reshape(32,5),axis=-1),0).ravel())
        return score(np.stack(preds),target,g),np.stack(preds)
    if typ=='no':form='nogeo'
    mids=[predict(c,x[p[0]],t[p[0]],h[p[0]],model,cfg,form) for p in w]
    ys=[];future_proj=[];swap_arrays=[]
    for n,p in enumerate(w):
        i=p[0];z=mids[n]
        if audit=='measured' and depth>1:z=x[p[1]]
        if audit=='skip' and depth>1:z=np.maximum(x[i]+lift(x[i],model[-1][t[i]] if cfg['reference'] else np.zeros(160)),0)
        variants=[z]
        if audit=='swap' and depth>1:
            others=np.flatnonzero((g!=g[n])&(t[w[:,0]]==t[i])&(h[w[:,0]]==h[i]))
            assert len(others)
            # Transfer the other individual's quantile movement while preserving the observed origin.
            variants=[np.maximum(x[i]+lift(x[i],q(mids[o])-q(x[w[o,0]])),0) for o in others]
        predictions=[]
        for v in variants:
            for idx in p[1:]:
                v=predict(c,v,t[idx],h[idx],model,cfg,form)
            predictions.append(q(v))
            if audit!='swap':future_proj.append(np.quantile(v@projection,LEVEL,axis=0).T.ravel())
        ys.append(predictions[0]);swap_arrays.append(np.stack(predictions))
    if audit=='swap': 
        err=[np.sqrt(((arr-y)**2).mean(1)).mean() for arr,y in zip(swap_arrays,target)]
        by={str(gg):float(np.mean(np.array(err)[g==gg])) for gg in np.unique(g)}
        return {'mean':float(np.mean(list(by.values()))),'groups':by},swap_arrays
    ys=np.stack(ys);s=score(ys,target,g)
    projected_true=np.stack([np.quantile(qdata['target'][idx]@projection,LEVEL,axis=0).T.ravel() for idx in w[:,-1]])
    s['new_projection']=score(np.stack(future_proj),projected_true,g)['mean']
    return s,ys

def main():
    build();out=Path('out');out.mkdir(exist_ok=True)
    candidates=[];ledger=[];arrays={};best={};bestres={};configs={};profile={}
    denom={c:score(a['sourceq'][stage[c,'val',2][:,0]],a['targetq'][stage[c,'val',2][:,-1]],a['group_id'][stage[c,'val',2][:,0]])['mean'] for c in cohorts}
    scales=[512,1024,2048,4096,8192,16384,32768,65536,98304,len(pool)]
    sequence=list(itertools.product([.0003,.003,.03,.3,1.],[0.,.25,.5,.75,1.],[True,False]))
    # Same budget, no previously evaluated test score enters any acceptance.
    for block in range(5):
        parent=BASE.copy() if block==0 else best['geo'].copy()
        for j in range(10):
            n=block*10+j+51; cfg=parent.copy()
            if block==0:mod={'n':min(scales[j],len(pool))};what='static training prefix'
            elif block==1:
                spec=[(32,2),(32,4),(32,12),(64,4),(64,12),(96,8),(128,8),(128,16),(256,4),(256,16)]
                k,r=spec[j];mod=dict(k=k,r=r);what='neighbourhood bandwidth and tangent rank'
            elif block==2:
                spec=[('std','local',1),('cos','local',1),('raw','local',3),('std','local',3),('cos','local',3),('raw','eig',1),('raw','eig',3),('std','eig',3),('raw','local',5),('std','local',5)]
                metric_,mode_,kn=spec[j];mod=dict(metric=metric_,mode=mode_,kn=kn);what='distance, overlapping neighbourhood or spectrum'
            elif block==3:
                spec=[(.1,1,0.),(.25,1,0.),(.5,1,0.),(.75,1,0.),(1.,1,0.),(0.,2,0.),(.25,2,0.),(0.,2,1.),(.5,2,1.),(0.,3,.5)]
                frac,sub,conf=spec[j];mod=dict(context=frac,sub=sub,conf=conf);what='context-matched unlabeled cells, substep or confidence'
            else:
                spec=[(.25,.25,.003),(.25,.5,.003),(.25,.75,.03),(.5,.25,.003),(.5,.75,.03),(.75,.25,.003),(.75,.5,.03),(.1,.8,.003),(.35,.9,.003),(.65,.7,.003)]
                gain,mix,alpha=spec[j];mod=dict(gain=gain,mix=mix,alpha=alpha);what='calibrate shared and directional residual strength'
            cfg.update(mod);cfg['n']=min(cfg['n'],len(pool)); configs.setdefault('geo',{})[n]=cfg.copy()
            rec={'round':n,'change':what+' '+str(mod),'parent':parent.copy(),'development':{},'decision':{}}
            for typ in ('geo','no','direct'):
                if typ=='geo':cur=cfg
                else:
                    alpha,gain,ref=sequence[n-51]
                    cur=dict(BASE,alpha=alpha,gain=gain,reference=ref);configs.setdefault(typ,{})[n]=cur
                res={};res1={};agg=0.
                for c in cohorts:
                    sel,ps=evaluate(cur,typ,source=c)
                    arrays[f'dev_{n}_{typ}_{c}']=ps
                    res[c]=sel['mean'];agg+=sel['mean']/denom[c]/len(cohorts)
                accept=agg<bestres.get(typ,(1e10,))[0]; rec['development'][typ]={'normalized':agg,'scores':res}
                if accept:bestres[typ]=(agg,n);best[typ]=cur.copy()
                rec['decision'][typ]='accept' if accept else 'retain earlier'
            ledger.append(rec); print(n,rec['development']['geo'],rec['decision']['geo'],flush=True)
        (out/'ledger.json').write_text(json.dumps(ledger,indent=1))
    # Freeze the three families before evaluating any test labels.
    (out/'frozen.json').write_text(json.dumps({'best':best,'selection':bestres,'controls':configs},indent=1))
    scores={}
    for dest in cohorts+['HUES8']:
        src='Cuomo' if dest=='HUES8' else dest
        for d in (1,2,3):
            for method in ['geo','no','direct','rotate','wrong','trace','global','nogeo','skip','measured','swap','persistence','stage_mean']:
                if method in ('skip','measured','swap') and d==1:continue
                cfg=best.get(method,best['geo']);typ=method if method in ('no','direct') else 'geo'
                form=method if method in ('rotate','wrong','trace','global','nogeo') else 'own';audit=method if method in ('measured','skip','swap') else None
                w=stage[dest,'test',d]
                if not len(w):continue
                qd=ext if dest=='HUES8' else a
                if method in ('persistence','stage_mean'):
                    group=qd['group_id'][w[:,0]]
                    if method=='persistence':p=qd['sourceq'][w[:,0]]
                    else:
                        tr=stage[src,'train',d];ref=a['targetq'][tr[:,-1]];tt=a['source_time_hours'][tr[:,0]]
                        p=np.stack([weights(a['group_id'][tr[tt==v,0]])@ref[tt==v] for v in qd['source_time_hours'][w[:,0]]])
                    sc=score(p,qd['targetq'][w[:,-1]],group)
                else:sc,p=evaluate(cfg,typ,'test',d,src,dest,form,audit)
                key=f'{dest}_{d}_{method}';scores[key]=sc
                if audit=='swap':
                    for j,pa in enumerate(p):arrays[key+str(j)]=pa
                else:arrays[key]=p
                arrays[f'{dest}_{d}_windows']=w
    # Fixed-configuration temporal supervision budgets; full training unlabeled geometry stays fixed.
    curve={}
    for c in cohorts:
        for frac in (.4,.7,1.):
            for mode in ('own','rotate','wrong','trace','nogeo'):
                sc,pa=evaluate(best['geo'],'geo','test',2,c,c,mode,subset=frac)
                key=f'{c}_{frac}_{mode}';curve[key]=sc;arrays['curve_'+key]=pa
    (out/'summary.json').write_text(json.dumps({'results':scores,'curve':curve,'pool':len(pool),'best':best,'selected':bestres},indent=1))
    np.savez_compressed(out/'forecasts.npz',**arrays);np.savez_compressed(out/'weights.npz',**models,**atlasweights)
    print('COMPLETE',bestres,flush=True)
if __name__=='__main__':
    main()

