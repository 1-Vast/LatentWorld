"""Matched three-time filtering, history probes, and held-culture scoring."""
import hashlib
import json
from pathlib import Path
import argparse
import time
import numpy as np

Q = (.1,.3,.5,.7,.9)
ALPHA = (.0003,.003,.03,.3)
G = (0.,.25,.5,.75,1.)
D = 160

def amount(bag, axes):
    return np.quantile(bag[:,axes],Q,axis=0).T.flatten()

def balance(groups):
    w=np.array([1./sum(groups==g) for g in groups]);return w/w.sum()

def report(v,groups):
    mono={str(g):float(v[groups==g].mean()) for g in np.unique(groups)}
    return {'mean':float(np.mean(list(mono.values()))),'groups':mono}

def rmse(pred,true,groups):
    return report(np.sqrt(np.mean((pred-true)**2,axis=1)),groups)

def load(path,axes=None):
    f=np.load(path,allow_pickle=False)
    d={k:f[k] for k in ['group_id','source_id','target_id','step_index','trajectory_id','source_time_hours','elapsed_hours','background_id','split','source_observed','target_observed','feature_names']}
    tr=d['split']=='train'
    if axes is None:
        ids=np.flatnonzero((d['source_observed'][tr]&d['target_observed'][tr]).all(0));first=np.sort(np.random.default_rng(406).choice(ids,32,replace=False))
        extra=np.sort(np.random.default_rng(927).choice(np.setdiff1d(ids,first),32,replace=False));axes=np.r_[first,extra]
        for k in ('group_id','source_canonical_donor_id'):
            for role in ('val','test'):
                assert set(f[k][tr]).isdisjoint(f[k][d['split']==role])
    d['available']=(d['source_observed'][:,axes]&d['target_observed'][:,axes]).all(0)
    assert d['available'][:32].all()
    d['axes']=axes
    pairs=[]
    for key in np.unique(d['trajectory_id']):
        ix=np.where(d['trajectory_id']==key)[0]; ix=ix[np.argsort(d['step_index'][ix])]
        assert np.all(d['source_id'][ix[1:]]==d['target_id'][ix[:-1]])
        assert len(set(d['split'][ix]))==1 and len(set(d['group_id'][ix]))==1
        pairs.extend(zip(ix[:-1],ix[1:]))
    d['pairs']=np.array(pairs);d['time']=d['source_time_hours']/24;d['h']=d['elapsed_hours']/24
    for side in ('source','target'):
        x=f[side+'_x'];v=f[side+'_valid']
        d[side]=np.stack([amount(row[mask],axes) for row,mask in zip(x,v)])
        if side=='source':
            for budget in (4,16):
                halves=[];counts=[]
                for row,mask,label in zip(x,v,d['source_id']):
                    bag=row[mask];n=min(budget,len(bag)//2);assert n>=1
                    seed=int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'big')
                    picks=np.random.default_rng(seed).permutation(len(bag))[:2*n]
                    halves.append([amount(bag[picks[:n]],axes),amount(bag[picks[n:]],axes)])
                    counts.append(n)
                d['half'+str(budget)]=np.stack(halves);d['count'+str(budget)]=np.array(counts)
    return d

def features(z,t,h):
    return np.column_stack((np.ones(len(z)),np.log1p(t),np.log1p(h),z/np.sqrt(z.shape[1])))

def fit(x,y,t,h,groups,alpha):
    w=balance(groups);m=w@x;s=np.maximum(np.sqrt(w@((x-m)**2)),.15)
    X=features((x-m)/s,t,h);C=np.linalg.solve((X.T*w)@X+alpha*np.eye(X.shape[1]),(X.T*w)@y)
    return m,s,C

def apply(p,x,t,h):
    m,s,C=p;return features((x-m)/s,t,h)@C

def sortedq(x):
    return np.sort(x.reshape(len(x),-1,5),axis=-1).reshape(x.shape)

def advance(p,x,t,h):
    return sortedq(x+apply(p,x,t,h))

def execute(d,external,study,budget,out,mutation):
    prefix=study+'/'+str(budget)
    t,h,src,y,groups=d['time'],d['h'],d['source'],d['target'],d['group_id'];study_mask=d['background_id']==study
    train=np.where((d['split']=='train')&study_mask)[0]
    pairs=d['pairs']
    def subset(role):
        return pairs[(d['split'][pairs[:,0]]==role)&study_mask[pairs[:,0]]]
    a,b=subset('train').T
    i,j=subset('val').T
    def build(rows,fam,alpha):
        X=src[rows,:D]
        return fit(X,y[rows,:D]-X,t[rows],h[rows],groups[rows],alpha)
    def open_val(p):
        mid=advance(p,src[i,:D],t[i],h[i]); pred=advance(p,mid,t[j],h[j]);return rmse(pred,y[j,:D],groups[i])['mean']
    grid=[build(train,'transition',alpha) for alpha in ALPHA]
    pos=int(np.argmin([open_val(p) for p in grid]));alpha=ALPHA[pos];p=grid[pos]
    key='half'+str(budget)
    direct_models={}
    def predictors(data,i,j,mode):
        x=data['source'][i,:D]
        if mode=='direct':return x
        if mode=='direct_rich0':return data['source'][i]
        if mode=='direct_mid':return np.c_[x,data[key][j,0,:D]]
        if mode=='direct_rich':return np.c_[x,data[key][j,0,:]]
        if mode=='history_probe':return np.c_[x,data[key][j,0,:D],data['source'][i,D:]]
        raise ValueError(mode)
    for mode in ('direct','direct_rich0','direct_mid','direct_rich','history_probe'):
        X=predictors(d,a,b,mode);Xval=predictors(d,i,j,mode)
        pp=[fit(X,y[b,:D]-src[a,:D],t[a],h[a]+h[b],groups[a],al) for al in ALPHA]
        vs=[rmse(sortedq(src[i,:D]+apply(m,Xval,t[i],h[i]+h[j])),y[j,:D],groups[i])['mean'] for m in pp]
        direct_models[mode]=pp[int(np.argmin(vs))]
    ref={}
    for row in train:
        tag=(t[row],h[row]);mask=train[(t[train]==tag[0])&(h[train]==tag[1])]
        ref[tag]=balance(groups[mask])@(y[mask,:D]-src[mask,:D])
    # Estimate prior error using two disjoint contemporaneous views of the same size.
    prior=[]
    for u in np.unique(groups[a]):
        keep=train[groups[train]!=u];m=build(keep,'oof',alpha);mask=a[groups[a]==u]
        prior.append((mask,advance(m,src[mask,:D],t[mask],h[mask])))
    mu=np.zeros((len(d['source']),D))
    for mask,estimate in prior:mu[mask]=estimate
    halves=d[key][b,:,:D];w=balance(groups[a])
    P=np.maximum(0.,w@((mu[a]-halves[:,0])*(mu[a]-halves[:,1])))
    R=.5*w@((halves[:,0]-halves[:,1])**2)
    kd=np.divide(P,P+R,out=np.zeros_like(P),where=(P+R)>1e-12)
    mid=advance(p,src[i,:D],t[i],h[i]);delta=d[key][j,0,:D]-mid
    gv=[rmse(advance(p,sortedq(mid+g*delta),t[j],h[j]),y[j,:D],groups[i])['mean'] for g in G]
    gain=G[int(np.argmin(gv))]
    result={'ridge_alpha':alpha,'gain':gain,'kf_median':float(np.median(kd)),'scores':{}}
    ranges={};arrays={'W':p[2],'input_mean':p[0],'input_scale':p[1],'P':P,'R':R,'K':kd,
                        'genes':d['axes'],'k_scalar':np.array(gain),'ref_times':np.array(list(ref)),'ref_values':np.array(list(ref.values()))}
    for k,q in direct_models.items():
        for n,v in zip(('mean','scale','W'),q):arrays[k+'_'+n]=v
    for role,u,ix in [('val',d,subset('val')),('test',d,subset('test'))]+([('external',external,external['pairs'])] if study=='Cuomo' else []):
        i,j=ix.T;s=u['source'][i,:D];target=u['target'][j,:D];ts=u['time'];hs=u['h'];grp=u['group_id'][i]
        prior=advance(p,s,ts[i],hs[i]); obs=u[key][j,0,:D]; independent=u[key][j,1,:D]
        inn=obs-prior;refdelta=np.stack([ref[ti,hi] for ti,hi in zip(ts[i],hs[i])])
        wrong=np.array([np.flatnonzero((grp!=g)&(ts[i]==ts[row])&(hs[i]==hs[row]))[n%np.sum((grp!=g)&(ts[i]==ts[row])&(hs[i]==hs[row]))] for n,(row,g) in enumerate(zip(i,grp))])
        # Wrong-observation innovation and wrong predicted displacement retain one's prior/start.
        mids={'open':prior,'common':s+refdelta,'swap_pred':s+(prior-s)[wrong],'observed':obs,'full_observed':u['source'][j,:D],
              'filter':sortedq(prior+gain*inn),'swap_obs':sortedq(prior+gain*inn[wrong]),'diag':sortedq(prior+inn*kd)}
        preds={k:advance(p,m,ts[j],hs[j]) for k,m in mids.items()}
        for mode,q in direct_models.items():
            if not u['available'].all() and mode in ('direct_rich','history_probe','direct_rich0'):continue
            X=predictors(u,i,j,mode);preds[mode]=sortedq(s+apply(q,X,ts[i],hs[i]+hs[j]))
        arrays[role+'_rows']=ix;arrays[role+'_wrong']=wrong;arrays[role+'_truth']=target;arrays[role+'_mid_independent']=independent
        result[role+'_n']={'windows':len(i),'groups':len(set(grp)),'half_range':[int(u['count'+str(budget)][j].min()),int(u['count'+str(budget)][j].max())]}
        for mode,pr in preds.items():
            sc=rmse(pr,target,grp);arr=np.abs(pr-target)
            if role=='val':ranges[mode]=np.quantile(arr,.8,axis=0)
            radius=ranges[mode]
            sc['coordinate_coverage80']=report((arr<=radius).mean(1),grp)['mean'];sc['interval_width80']=float(2*radius.mean())
            if mode in mids:sc['mid_independent_rmse']=rmse(mids[mode],independent,grp)['mean']
            # Final incremental functional after removing the train-reference baseline.
            update=pr-preds['common'];truth=target-preds['common']
            sc['gain_term']=report((2*update*truth-update**2).mean(1),grp)['mean']
            sc['wins_vs_common']=sum(v<rmse(preds['common'],target,grp)['groups'][g] for g,v in sc['groups'].items())
            result['scores'][role+'/'+mode]=sc
            arrays[role+'/'+mode]=pr
    np.savez_compressed(out/(study+'_'+str(budget)+'.npz'),**arrays)
    return result

def main():
    ap=argparse.ArgumentParser();ap.add_argument('data');ap.add_argument('external');ap.add_argument('output',type=Path);ap.add_argument('--alter-test',action='store_true');args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True); tic=time.monotonic();d=load(args.data);e=load(args.external,d['axes'])
    if args.alter_test:d['target'][d['split']=='test']+=3;e['target']+=3
    r={}
    for study in ('Cuomo','Jerber'):
        for b in (16,4):r[study+'/'+str(b)]=execute(d,e,study,b,args.output,args.alter_test)
    (args.output/'summary.json').write_text(json.dumps(r,indent=2))
    print('seconds',round(time.monotonic()-tic,2))
    for k,s in r.items(): print(k,s['gain'],{n:round(v['mean'],5) for n,v in s['scores'].items() if n[:5]=='test/'})
if __name__=='__main__':main()
