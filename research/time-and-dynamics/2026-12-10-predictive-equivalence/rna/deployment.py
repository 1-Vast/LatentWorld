"""Fit heads from out-of-culture generated states; keep first-stage and tests frozen."""
from pathlib import Path
import sys,json
import numpy as np
sys.path.insert(0,'/root/autodl-tmp/lcw_route1_state12_20261210/reuse')
from reuse import load,windows,balance,metric,from_errors,ALPHAS

def norm(x,w):
    m=w@x
    return m,np.maximum(np.sqrt(w@((x-m)**2)),.15)

def design(x,m,s,t,h):
    return np.c_[np.ones(len(x)),np.log1p(t/24),np.log1p(h/24),(x-m)/s/np.sqrt(x.shape[1])]

def fit(x,y,w,alpha):
    H=(x.T*w)@x+alpha*np.eye(x.shape[1])
    return np.linalg.solve(H,(x.T*w)@y),H

def main(data,folder):
    out=Path(folder);old=json.loads((out/'paired.json').read_text())
    w=np.load(out/'weights.npz');previous=np.load(out/'predictions.npz')
    a=load(data,w['panel'],np.r_[w['taskA'],w['taskB']]);allw=windows(a,2)
    records={};saved={};mdl={};audit={}
    for c in ('Cuomo','Jerber'):
        win=allw[a['background_id'][allw[:,0]]==c];i,j=win.T
        t=a['source_time_hours'][i];h=a['elapsed_hours'][i];h2=a['elapsed_hours'][j];g=a['group_id'][i];s=a['split'][i]
        it=np.flatnonzero(s=='train');iv=np.flatnonzero(s=='val');te=np.flatnonzero(s=='test')
        x=a['source'][i];mid=a['source'][j];y=a['response'][j]
        sel=old[c]['selection'];ed=np.flatnonzero((a['background_id']==c)&(a['split']=='train'))
        def make_neutral(train):
            out=np.zeros_like(x)
            for tt in np.unique(t):
                ix=train[t[train]==tt]
                assert len(ix) and len(set(h[t==tt]))==1 and len(set(h2[t==tt]))==1
                out[t==tt]=x[t==tt]+balance(g[ix])@(mid[ix]-x[ix])
            return out
        def make_reader(edges):
            z=a['source'][edges];ww=balance(a['group_id'][edges]);m,sd=norm(z,ww)
            feat=design(z,m,sd,a['source_time_hours'][edges],a['elapsed_hours'][edges])
            b=fit(feat,a['response'][edges,:32],ww,sel['readerA'])[0]
            return b,m,sd
        def estimate(train,edges,tag):
            neutral=make_neutral(train);ww=balance(g[train])
            m,sd=norm(x[train],ww);z=design(x,m,sd,t,h)
            full,H=fit(z[train],(mid-neutral)[train],ww,sel['first_stage']);ev,U=np.linalg.eigh(H)
            root=(U*np.sqrt(ev))@U.T;inv=(U/np.sqrt(ev))@U.T;D=root@full
            reader,_,rs=make_reader(edges);C=reader[3:]/rs[:,None]/np.sqrt(x.shape[1])
            v,Q=np.linalg.eigh(C@C.T);metricroot=(Q*np.sqrt(np.maximum(v,0)))@Q.T
            # Nested out-of-training-culture signature for this outer first-stage fit.
            ys=np.empty((len(train),32))
            for held in np.unique(g[train]):
                mask=g[train]==held;ids=train[mask];other=train[~mask]
                r,mr,sr=make_reader(edges[a['group_id'][edges]!=held])
                seq=make_neutral(other)
                ys[mask]=y[ids,:32]-design(seq[ids],mr,sr,t[ids]+h[ids],h2[ids])@r
            signature=fit(z[train],ys,ww,sel['first_stage'])[0];BB={}
            for method,mat in [('reconstruct',D),('future',D@metricroot),('actual_crossfit',root@signature)]:
                P=np.linalg.svd(mat,full_matrices=False)[0][:,:4]
                b=inv@P@(P.T@D) if method!='actual_crossfit' else inv@P@(P.T@root@signature)@np.linalg.pinv(C,rcond=1e-8)
                BB[method]=neutral+z@b
                mdl[f'{c}_{tag}_{method}']=b
            mdl[f'{c}_{tag}_first_rows']=win[train]
            mdl[f'{c}_{tag}_reader_rows']=edges
            return BB,neutral
        full,neutral=estimate(it,ed,'full')
        rep={m:v.copy() for m,v in full.items()};ref=neutral.copy()
        for held in np.unique(g[it]):
            ix=it[g[it]!=held];rows=it[g[it]==held];rs=ed[a['group_id'][ed]!=held]
            assert held not in g[ix] and held not in a['group_id'][rs];part,zero=estimate(ix,rs,str(held))
            for m in full:rep[m][rows]=part[m][rows]
            ref[rows]=zero[rows]
        rec={};records[c]=rec;delta={};audit[c]=delta
        for m in full:
            delta[m]=float(abs(previous[f'{c}_{m}_4_mid']-full[m][te]).max());assert delta[m]<2e-7
        rep.update(skip=ref,direct=x,measured=mid)
        def deploy(typ,states):
            # All heads share identical widths, training windows and validation budget.
            ww=balance(g[it]);rm,rs=norm(states[it],ww);ft=design(states,rm,rs,t+h,h2)
            output={};rec[typ]=output; saved[c+'_'+typ+'_states']=states
            for k,name in enumerate(('A','B')):
                sl=slice(k*32,k*32+32)
                opts=[]
                for alpha in ALPHAS:
                    b,_=fit(ft[it],y[it,sl],ww,alpha);v=metric(ft[iv]@b,y[iv,sl],g[iv])['mean']
                    opts.append((v,alpha,b))
                _,alpha,b=min(opts,key=lambda row:row[0]);p=ft[te]@b
                mdl[f'{c}_{typ}_{name}_b']=b;mdl[f'{c}_{typ}_rm']=rm;mdl[f'{c}_{typ}_rs']=rs
                output[name]={'score': metric(p,y[te,sl],g[te]),'alpha':alpha}
                saved[f'{c}_{typ}_{name}_prediction']=p
                if typ in full:
                    physical=old[c]['rank'][f'{typ}_4'][name]
                    output[name]['measured_edge_trained']=physical
                    skip=design(neutral[te],rm,rs,t[te]+h[te],h2[te])@b
                    output[name]['skip']=metric(skip,y[te,sl],g[te]);saved[f'{c}_{typ}_{name}_skip']=skip
                    err=[]
                    for n,row in enumerate(te):
                        others=te[(g[te]!=g[row])&(t[te]==t[row])]
                        assert len(others)
                        pp=design(neutral[row]+full[typ][others]-neutral[others],rm,rs,t[others]+h[others],h2[others])@b
                        saved[f'{c}_{typ}_{name}_swap_{n}']=pp
                        err.append(np.sqrt(((pp-y[row,sl])**2).mean(1)).mean())
                    output[name]['swap']=from_errors(np.array(err),g[te])
                if typ=='measured':
                    for m in full:
                        p=design(full[m][te],rm,rs,t[te]+h[te],h2[te])@b
                        output[name]['on_'+m]=metric(p,y[te,sl],g[te]);saved[f'{c}_{typ}_on_{m}_{name}']=p
        for m,states in rep.items():deploy(m,states)
        saved[c+'_pairs']=win
        print(c,[(m,*(round(rec[m][o]['score']['mean'],6) for o in ('A','B'))) for m in rep])
    np.savez_compressed(out/'deployment_predictions.npz',**saved);np.savez_compressed(out/'deployment_weights.npz',**mdl)
    (out/'deployment.json').write_text(json.dumps({'results':records,'refit_linf':audit},indent=1))

if __name__=='__main__':main(*sys.argv[1:])
