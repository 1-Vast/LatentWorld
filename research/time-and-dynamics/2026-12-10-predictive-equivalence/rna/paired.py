"""Paired reconstruction/functional-metric reduced-rank regression of midpoint innovations."""
from pathlib import Path
import sys,json
import numpy as np

sys.path.insert(0,'/root/autodl-tmp/lcw_route1_state12_20261210/reuse')
from reuse import load,windows,balance,metric,from_errors,ALPHAS
RANKS=(1,4,8,16,32,160)
def main(formal,folder):
    out=Path(folder);out.mkdir(exist_ok=True,parents=True)
    with np.load(formal) as f:
        tr=f['split']=='train';shared=np.flatnonzero((f['source_observed'][tr]&f['target_observed'][tr]).all(0))
        panel=np.sort(np.random.default_rng(406).choice(shared,32,replace=False))
        taskA=np.sort(np.random.default_rng(1701).choice(np.setdiff1d(shared,panel),32,replace=False))
        taskB=np.sort(np.random.default_rng(1722).choice(np.setdiff1d(shared,np.r_[panel,taskA]),32,replace=False))
    a=load(formal,panel,np.r_[taskA,taskB]); ps=windows(a,2);betas={'panel':panel,'taskA':taskA,'taskB':taskB};preds={};report={}
    def fit(z,y,w,alpha):
        h=(z.T*w)@z+alpha*np.eye(z.shape[1]);return np.linalg.solve(h,(z.T*w)@y),h
    def norm(x,w):
        mu=w@x;sd=np.maximum(np.sqrt(w@((x-mu)**2)),.15)
        return mu,sd
    for c in sorted(set(a['background_id'])):
        q=ps[a['background_id'][ps[:,0]]==c]; i,j=q.T
        t=a['source_time_hours'][i];h=a['elapsed_hours'][i];v=a['elapsed_hours'][j];s=a['split'][i];g=a['group_id'][i]
        it=np.flatnonzero(s=='train');iv=np.flatnonzero(s=='val');te=np.flatnonzero(s=='test')
        x=a['source'][i];mid=a['source'][j];y=a['response'][j]; read_x=a['source'];read_y=a['response']
        tag=[(t[k],h[k],v[k]) for k in range(len(i))]
        def ref(obs,keys,train,groups):
            values={}
            for key in set(keys[k] for k in train):
                inds=np.array([k for k in train if keys[k]==key]); values[key]=balance(groups[inds])@obs[inds]
            return np.stack([values[key] for key in keys])
        neutral=x+ref(mid-x,tag,it,g);target=mid-neutral;endref=ref(y,tag,it,g);w=balance(g[it]);xm,xs=norm(x[it],w)
        z=np.c_[np.ones(len(x)),np.log1p(t/24),np.log1p(h/24),(x-xm)/xs/np.sqrt(x.shape[1])]
        # Readers see real one-step edges disjoint from evaluation groups.
        ids=np.flatnonzero(a['background_id']==c);allg=a['group_id'][ids];times=a['source_time_hours'][ids];ds=a['elapsed_hours'][ids]
        roles=a['split'][ids];trids=np.flatnonzero(roles=='train');vaids=np.flatnonzero(roles=='val');ww=balance(allg[trids]); rm,rs=norm(read_x[ids][trids],ww)
        def readfeats(s,p,h):
            return np.c_[np.ones(len(s)),np.log1p(p/24),np.log1p(h/24),(s-rm)/rs/np.sqrt(s.shape[1])]
        rr=readfeats(read_x[ids],times,ds); readers=[]
        selection={}
        for name,sl in [('A',slice(0,32)),('B',slice(32,64))]:
            opts=[]
            for alpha in ALPHAS:
                b,_=fit(rr[trids],read_y[ids][trids,sl],ww,alpha)
                val=metric(rr[vaids]@b,read_y[ids][vaids,sl],allg[vaids])['mean']
                opts.append((val,alpha,b))
            _,alpha,b=min(opts,key=lambda a:a[0]); readers.append(b);betas[c+'_reader'+name]=b;selection['reader'+name]=alpha
        C=readers[0][3:]/rs[:,None]/np.sqrt(mid.shape[1]); M=C@C.T
        evals,U=np.linalg.eigh(M); Mroot=(U*np.sqrt(np.maximum(evals,0.)))@U.T
        # Same ordinary ridge operator and penalty in both geometries.
        opts=[]
        for alpha in ALPHAS:
            b,H=fit(z[it],target[it],w,alpha);val=metric(z[iv]@b,target[iv],g[iv])['mean'];opts.append((val,alpha,b,H))
        _,alpha,full,H=min(opts,key=lambda u:u[0]);selection['first_stage']=alpha
        u,L=np.linalg.eigh(H);Hroot=(L*np.sqrt(u))@L.T;Hinvroot=(L*(1/np.sqrt(u)))@L.T;D=Hroot@full
        rec={'groups':sorted(set(g[te])),'windows':len(te),'selection':selection,'modalities':{},'targets':{},'rank':{}}
        report[c]=rec
        betas[c+'_xm']=xm;betas[c+'_xs']=xs;betas[c+'_rm']=rm;betas[c+'_rs']=rs;betas[c+'_full']=full
        preds[c+'_eval_pairs']=q[te];preds[c+'_actual_endpoint']=y[te];preds[c+'_neutral']=neutral[te]
        def read(state,k,idx):return readfeats(state,t[idx]+h[idx],v[idx])@readers[k]
        direct=[]
        for k,task in enumerate(('A','B')):
            sl=slice(k*32,(k+1)*32)
            opts=[]
            for al in ALPHAS:
                b,_=fit(z[it],y[it,sl]-endref[it,sl],w,al);vl=metric(endref[iv,sl]+z[iv]@b,y[iv,sl],g[iv])['mean'];opts.append((vl,al,b))
            _,al,b=min(opts,key=lambda a:a[0]);selection['direct'+task]=al;betas[c+'_direct'+task]=b
            res={}
            for name,p in [('direct',endref[te,sl]+z[te]@b),('common',endref[te,sl]),('skip',read(neutral[te],k,te)),('measured',read(mid[te],k,te))]:
                res[name]=metric(p,y[te,sl],g[te]);preds[c+'_'+task+'_'+name]=p
            rec['targets'][task]=res
        # Cross-fit the baseline functional prediction on other complete training cultures.
        # This new reduced-rank fit targets actual functional innovations, not teacher scores.
        actual_signal=np.empty((len(it),32))
        for group in np.unique(g[it]):
            train_reader=trids[allg[trids]!=group]
            keep=g[it]==group; held=it[keep]; train_pairs=it[~keep]
            fold_neutral=x[held]+ref(mid-x,tag,train_pairs,g)[held]
            wg=balance(allg[train_reader]); foldmean,foldscale=norm(read_x[ids][train_reader],wg)
            def fold_features(states,start,hours):
                return np.c_[np.ones(len(states)),np.log1p(start/24),np.log1p(hours/24),
                             (states-foldmean)/foldscale/np.sqrt(states.shape[1])]
            fold_design=fold_features(read_x[ids][train_reader],times[train_reader],ds[train_reader])
            held_design=fold_features(fold_neutral,t[held]+h[held],v[held])
            foldreader,_=fit(fold_design,read_y[ids][train_reader,:32],wg,selection['readerA'])
            actual_signal[keep]=y[held,:32]-held_design@foldreader
            assert group not in g[train_pairs] and group not in allg[train_reader]
            betas[f'{c}_excluded_{group}_source_rows']=ids[train_reader]
            betas[f'{c}_excluded_{group}_pair_ids']=q[train_pairs]
        betas[c+'_crossfit_signatures']=actual_signal
        signature,_=fit(z[it],actual_signal,w,selection['first_stage'])
        # Minimum-Euclidean-norm state-space lift satisfying the frozen scalar readout.
        bdirs,_,_=np.linalg.svd(Hroot@signature,full_matrices=False)
        generalized_inverse=np.linalg.pinv(C,rcond=1.e-8)
        for name,metric_root in [('reconstruct',np.eye(len(M))),('future',Mroot),('actual_crossfit',None)]:
            if metric_root is not None:
                dirs,_,_=np.linalg.svd(D@metric_root,full_matrices=False)
            else:
                dirs=bdirs
            for r in RANKS:
                basis=dirs[:,:r];B=full if r>=len(M) else Hinvroot@basis@(basis.T@D)
                if name=='actual_crossfit':
                    B=Hinvroot@basis@(basis.T@Hroot@signature)@generalized_inverse
                pred_innovation=z@B
                key=name+'_'+str(r);betas[c+'_'+key]=B
                preds[c+'_'+key+'_mid']=neutral[te]+pred_innovation[te]
                scores={'midpoint':metric(neutral[te]+pred_innovation[te],mid[te],g[te])}
                for k,task in enumerate(('A','B')):
                    sl=slice(k*32,(k+1)*32);targety=y[te,sl]
                    pred=read(neutral[te]+pred_innovation[te],k,te)
                    scores[task]=metric(pred,targety,g[te])
                    preds[c+'_'+key+'_'+task]=pred
                    err=[]
                    for n,row in enumerate(te):
                        others=te[(g[te]!=g[row])&(t[te]==t[row])&(h[te]==h[row])&(v[te]==v[row])]
                        assert len(others)
                        pp=read(neutral[row]+pred_innovation[others],k,np.full(len(others),row))
                        if r==4:preds[f'{c}_{key}_{task}_swap_{n}']=pp
                        err.append(np.sqrt(((pp-targety[n])**2).mean(1)).mean())
                    scores[task+'_swap']=from_errors(np.array(err),g[te])
                rec['rank'][key]=scores
        print(c,selection,'rank4',{key:{x:round(y['mean'],6) for x,y in rec['rank'][key].items()} for key in ('reconstruct_4','future_4')},'controls',{k:{x:round(y['mean'],6) for x,y in v.items()} for k,v in rec['targets'].items()})
    (out/'paired.json').write_text(json.dumps(report,indent=1));np.savez_compressed(out/'weights.npz',**betas);np.savez_compressed(out/'predictions.npz',**preds)
if __name__=='__main__':main(*sys.argv[1:])
