"""Independent checks of WM239A action secants, affine composition, gating and W4 scores."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.linalg import expm


EARLY=('acute','W1','C2','I2','C3','I3')
STATES=('W1','C2','I2','C3','I3','C4','I4')
GAP=148/168
GL_X,GL_W=np.polynomial.legendre.leggauss(16)


def equal(x,y):
    np.testing.assert_allclose(x,y,atol=8e-9,rtol=5e-8)


def early_fit(z):
    a,w,c,i=z;size=np.sum((w-a)**2+(c-w)**2);loss=[];forces=[]
    grid=np.linspace(.02,1.,99)
    for r in grid:
        h=GAP if r==1 else (1-r**GAP)/(1-r)
        b=(h*(w-r**GAP*a)+(c-r*w))/(1+h*h)
        e=np.r_[w-r**GAP*a-h*b,c-r*w-b]
        loss.append(e@e+.05*size*(r-.5)**2);forces.append(np.stack((i-r*w,b)))
    index=int(np.argmin(loss))
    return grid[index],forces[index]


def affine(L,b,t):
    # Row-vector homogeneous coordinates: [z,1] exp(t [[L,0],[b,0]]).
    n=len(b);A=np.zeros((n+1,n+1));A[:n,:n]=L;A[n,:n]=b
    T=expm(.5*t*A)
    def step(z):
        mid=np.r_[z,1.]@T;end=mid@T
        equal(end[-1],1.);return end[:-1]
    return step


def normal_equations(L,b,edges):
    grad=np.zeros_like(b)
    for s,e,t in edges:
        integ=sum(w*expm(.5*t*(u+1)*L) for u,w in zip(GL_X,GL_W))*(.5*t)
        grad+=(e-s@expm(t*L)-b@integ)@integ.T
    equal(grad,np.zeros_like(b))


def audit_fold(sf,test,source,panel,f,rows):
    cond,rep,y,symbols=panel;only=lambda c,r:np.flatnonzero((cond==c)&(rep==r)).item()
    other=[i for i in (1,2,3) if i!=test];train=np.array([[only(c,r) for r in other] for c in EARLY])
    np.testing.assert_array_equal(train,f['train_rows']);np.testing.assert_array_equal(other,f['calibration_numbers'])
    np.testing.assert_array_equal(f['phase_labels'],EARLY);assert f['test_number']==test
    assert not np.any(np.isin(cond[train],['C4','I4'])) and np.all(rep[train]!=test)
    names=[s.strip() for s in symbols];n=Counter(names);ids={s:i for i,s in enumerate(names) if s and n[s]==1}
    if source is None:
        enough=np.expm1(y[train[:4].ravel()]).mean(0)>=1
        score=np.array([i for i,s in enumerate(names) if s in ids and enough[i]])
    else:
        score=np.array([ids[s] for s in source['targets'] if s in ids])
    np.testing.assert_array_equal(score,f['score']);np.testing.assert_array_equal(symbols[score],f['genes'])
    xx=np.stack([y[np.ix_(idx,score)].mean(0) for idx in train]);equal(xx,f['train_means'])
    mu=xx[1];query=y[only('acute',test),score];equal(query,f['acute_query']);assert only('acute',test)==f['acute_row']
    contrast=y[np.ix_(train[4],score)]-y[np.ix_(train[5],score)];equal(contrast,f['gate_calibration_d3'])
    vdot=float(contrast[0]@contrast[1]);gate=vdot>0;assert bool(f['gate_on'])==gate
    equal(vdot,f['gate_cross_product']);equal(vdot/(np.linalg.norm(contrast[0])*np.linalg.norm(contrast[1])),f['gate_cosine'])
    truth={c:y[only(c,test),score] for c in STATES if np.any((cond==c)&(rep==test))}
    np.testing.assert_array_equal(list(truth),f['observed_conditions']);np.testing.assert_array_equal([only(c,test) for c in truth],f['observed_rows'])
    for c,x in truth.items():equal(x,f['truth_'+c])
    measured=set();max_direction=0.;max_composition=0.
    def emit(method,state):
        other_truth=truth;pred=dict(zip(STATES,state));measured.add(method)
        for s in STATES:equal(pred[s],f[method+'_'+s])
        for week in (3,4):
            for arm in 'CI':
                key=arm+str(week)
                if key not in other_truth:continue
                err=pred[key]-truth[key]
                for metric,base in [('endpoint',None),('change_from_W1','W1'),('change_from_previous',arm+str(week-1))]:
                    e=err if base is None else err-(pred[base]-truth[base])
                    rows.append((sf,test,week,arm,metric,method,float(e@e/len(e))))
            c,i='C'+str(week),'I'+str(week)
            if c in truth and i in truth:
                e=(pred[c]-pred[i])-(truth[c]-truth[i]);rows.append((sf,test,week,'pair','branch',method,float(e@e/len(e))))
    early_basis=np.linalg.svd(xx[:4]-mu,full_matrices=False)[2][:3].T
    # Compare only a G-by-3 subspace, never form a broad G-by-G projector.
    def check_basis(D,candidates):
        allowed=[]
        for a in candidates:
            if allowed:
                prev=np.stack(allowed).T;a=a-prev@(prev.T@a)
            if np.linalg.norm(a)>1e-9:allowed.append(a/np.linalg.norm(a))
            if len(allowed)==3:break
        A=np.stack(allowed).T;equal(D.T@D,np.eye(3));equal(np.linalg.svd(A.T@D,compute_uv=False),np.ones(3))
    for basis in ('early3','wk3_mean3','secant3'):
        D=f[basis+'_D'];a,w,c,i,c3,i3=xx
        fallback=[(c+i)*.5-w,c-w,i-w,*early_basis.T]
        candidates=early_basis.T if basis=='early3' else [c-i,w-a,(c3+i3)*.5-w if basis=='wk3_mean3' else c3-i3,*fallback]
        check_basis(D,candidates);z=(xx-mu)@D;a,w,c,i,c3,i3=z;z0=(query-mu)@D
        r0,b0=early_fit(z[:4]);equal(f[basis+'_early_rho'],r0);equal(f[basis+'_early_bias'],b0)
        scalar=lambda q,b,t:r0**t*q+(t if r0==1 else (1-r0**t)/(1-r0))*b
        cut0=scalar(z0,b0[1],GAP);equal(cut0,f[basis+'_matched_W1_z'])
        if basis=='early3' and not gate:
            s2=[scalar(cut0,b0[j],1.) for j in (1,0)];s3=[scalar(q,b0[1],1.) for q in s2]
            s4=[scalar(q,b0[j],1.) for q,j in zip(s3,(1,0))];zseq=np.stack([cut0,*s2,*s3,*s4])
            for off in ('off_pooled','off_borrow'):
                name='gated_'+off;equal(zseq,f[name+'_z']);emit(name,mu+zseq@D.T)
        d2,d3=c-i,c3-i3;n2,n3=np.linalg.norm(d2),np.linalg.norm(d3);u=d2/n2
        v=d3-(u@d3)*u;orth=np.linalg.norm(v)
        if orth>1e-9:v/=orth
        else:
            v=np.eye(3)[np.argmin(np.abs(u))];v-=u*(v@u);v/=np.linalg.norm(v)
        theta=np.arctan2(orth,d3@u) if n3>1e-9 else 0.;alpha=np.clip(n3/n2,.02,1.)
        along=np.clip(d3@u/n2,.02,1.);U=np.outer(u,u);plane=U+np.outer(v,v);J=np.outer(u,v)-np.outer(v,u);I=np.eye(3)
        for key,val in [('theta',theta),('rho',alpha),('parallel_rho',along),('plane',plane),('oriented_generator',J),('norm2',n2),('norm3',n3)]:
            equal(val,f[basis+'_'+key])
        ring=np.log(alpha)*plane+np.log(r0)*(I-plane)
        laws={'ordinary':np.log(along)*U+np.log(r0)*(I-U),'same_norm_no_angle':ring,'rotate':ring+theta*J,'reverse':ring-theta*J}
        if n3>1e-9:
            applied=d2@expm(laws['rotate']);expected=d3*(alpha*n2/n3);equal(applied,expected)
            max_direction=max(max_direction,float(np.linalg.norm(applied-expected)))
        for name,L in laws.items():
            assert np.linalg.eigvalsh(.5*(L+L.T)).max()<1e-8
            for off,Lo in [('off_pooled',np.log(r0)*I),('off_borrow',L)]:
                tag='_'.join((basis,name,off));equal(L,f[tag+'_L_on']);equal(Lo,f[tag+'_L_off'])
                bon,boff=f[tag+'_force_on'],f[tag+'_force_off']
                normal_equations(L,bon,[(a,w,GAP),(w,c,1.),(c,c3,1.),(i,i3,1.)]);normal_equations(Lo,boff,[(w,i,1.)])
                on=affine(L,bon,1.);away=affine(Lo,boff,1.)
                for prefix,cut in [('single_flow',affine(L,bon,GAP)(z0)),('matched_W1',cut0)]:
                    s2=[on(cut),away(cut)];s3=[on(q) for q in s2];s4=[on(s3[0]),away(s3[1])]
                    d=s3[0]-s3[1]-(s2[0]-s2[1])@expm(L);equal(d,np.zeros(3));max_composition=max(max_composition,float(np.max(np.abs(d))))
                    zseq=np.stack([cut,*s2,*s3,*s4]);label=tag+'_'+prefix
                    equal(zseq,f[label+'_z']);pred=mu+zseq@D.T;emit(label,pred)
                    if gate and (basis,name,prefix)==('secant3','rotate','single_flow'):
                        equal(zseq,f['gated_'+off+'_z']);emit('gated_'+off,pred)
    a,w,c,i,c3,i3=xx;center=(c3+i3)*.5;inc_on=c-w;inc_off=i-w
    ref={'W3_path_hold':[c3,i3,c3,i3],'W3_mean_add_week2':[center,center,center+inc_on,center+inc_off],
         'W3_path_add_week2':[c3,i3,c3+inc_on,i3+inc_off],'W3_path_latest_moves':[c3,i3,c3+c3-c,i3+inc_off],
         'last_action':[center,center,center,i],'zero_branch_hold_W1':[w,w,w,w]}
    r0,_=early_fit((xx[:4]-mu)@early_basis)
    for name,late in ref.items():
        pred=np.stack([w,c,i,*late]);emit('direct_'+name,pred)
        time=np.array([1,2,2,3,3,4,4]);emit('direct_'+name+'_acute',pred+r0**(time[:,None]-20/168)*(query-a))
    for week in (3,4):
        for arm in 'CI':
            key=arm+str(week)
            if key not in truth:continue
            for metric,base in [('change_from_W1','W1'),('change_from_previous',arm+str(week-1))]:
                d=truth[key]-truth[base];rows.append((sf,test,week,arm,metric,'zero_change',float(d@d/len(d))))
    assert measured=={s[:-3] for s in f if s.endswith('_W1') and s!='truth_W1'}
    return dict(source_fold=sf,held_number=test,gene_count=len(score),gate_open=gate,gate_calibration_dot=vdot,
                methods=len(measured),secant_error=max_direction,common_ON_composition_error=max_composition)


def main(args):
    import secant_flow

    ref=json.loads((args.run/'summary.json').read_text());assert sha256(args.panel.read_bytes()).hexdigest()==ref['panel_sha256']
    with np.load(args.panel,allow_pickle=False) as a:
        counts=a['counts'];expr=np.log1p(counts*(1e6/counts.sum(axis=1,dtype=np.int64)[:,None]));equal(expr,a['log_cpm'])
        cond,rep,genes=a['condition'],a['rep'],a['gene_symbol'];schedule=a['weekly_actions']
        assert len(rep)==29 and set(rep[cond=='C4'])=={1,2} and set(rep[cond=='I4'])=={1,2,3}
        assert (schedule[np.isin(cond,['C3','I3']),2]==1).all()
        assert (schedule[cond=='I4',3]==0).all() and (schedule[cond=='C4',3]==1).all()
    panel=(cond,rep,expr,genes);folds=[0] if args.broad else list(range(5))
    if not args.broad and not args.source:raise ValueError('--source is required for WM989 target panels')
    source_dir=args.source
    if source_dir and not (source_dir/'fold_0.npz').is_file():source_dir=source_dir/'seen'
    assert ref['primary_source_fold']==0 and len(ref['wm_panel_sha256'])==(0 if args.broad else 5)
    assert set(args.run.glob('source*_rep*.npz'))=={args.run/f'source{sf}_rep{r}.npz' for sf in folds for r in (1,2,3)}
    rows=[];checks=[];negative=None
    for sf in folds:
        src=None
        if not args.broad:
            p=source_dir/f'fold_{sf}.npz';assert sha256(p.read_bytes()).hexdigest()==ref['wm_panel_sha256'][sf]
            with np.load(p,allow_pickle=False) as file:src={k:file[k] for k in ('targets','panel_A','panel_B')}
        for r in (1,2,3):
            with np.load(args.run/f'source{sf}_rep{r}.npz',allow_pickle=False) as file:fit=dict(file)
            result=audit_fold(sf,r,src,panel,fit,rows);checks.append(result)
            old=next(d for d in ref['training_diagnostics'] if d['source_fold']==sf and d['held_number']==r)
            assert old['gate_open']==result['gate_open'] and old['score_genes']==result['gene_count']
            equal(old['d3_cross_product'],result['gate_calibration_dot'])
            if sf==0 and r==1:
                # All five late RNA libraries are physically permuted. Preserve the input metadata,
                # proposal/score axis and earlier RNA, and rerun the producer's entire held fold.
                ix=np.flatnonzero(np.isin(cond,['C4','I4']));fake=expr.copy();fake[ix]=expr[np.roll(ix,1)]
                captured={};modified=[]
                with patch.object(secant_flow.np,'savez_compressed',side_effect=lambda dst,**values:captured.update(values)):
                    secant_flow.fold(sf,r,(cond,rep,fake,genes),src,args.out.parent,modified)
                assert set(captured)==set(fit)
                for key,v in captured.items():
                    if key in ('truth_C4','truth_I4'):
                        assert not np.array_equal(v,fit[key]);continue
                    if np.asarray(v).dtype.kind in 'biuf':equal(v,fit[key])
                    else:np.testing.assert_array_equal(v,fit[key])
                reference_loss={tuple(x[:-1]):x[-1] for x in rows};changed=max(abs(val[-1]-reference_loss[tuple(val[:-1])])
                    for val in modified if val[2]==4 and val[4]=='branch')
                assert changed>1e-7
                negative=dict(source_fold=sf,held_number=r,permuted_W4_libraries=len(ix),
                              unchanged_nontruth_or_earlytruth_arrays=len(fit)-2,max_change_W4_branch_mse=float(changed))
        print('Verified source fold',sf,flush=True)
    keys=['source_fold','test_number','week','arm','metric','method'];df=pd.DataFrame(rows,columns=keys+['mse'])
    saved=pd.read_csv(args.run/'unit_losses.csv').set_index(keys).sort_index().mse
    new=df.set_index(keys).sort_index().mse;assert new.index.is_unique;pd.testing.assert_index_equal(new.index,saved.index);equal(saved,new)
    bynumber=df.groupby(['source_fold','week','metric','method','test_number']).mse.mean()
    scores=bynumber.groupby(['source_fold','week','metric','method']).mean()
    for name,vals in [('by_number',bynumber),('scores',scores)]:
        old=pd.read_csv(args.run/(name+'.csv')).set_index(vals.index.names).rmse.sort_index()
        pd.testing.assert_index_equal(vals.index,old.index);equal(np.sqrt(vals),old)
    for method,metrics in ref['fold0_W4'].items():
        for m,v in metrics.items():equal(v,np.sqrt(scores.loc[(0,4,m,method)]))
    for method,v in ref['fold0_individual_branch_RMSE'].items():
        b=bynumber.loc[(0,4,'branch',method)];assert set(map(str,b.index))==set(v)=={'1','2'}
        for r,v0 in b.items():equal(np.sqrt(v0),v[str(r)])
    assert negative is not None
    receipt=dict(verified=True,broad=args.broad,source_gene_lists=len(folds),target_studies=1,
                 W4_complete_branch_numbers=2,W4_intermittent_library_numbers=3,score_units=len(new),
                 aggregate_values=len(scores),by_number_values=len(bynumber),max_unit_mse_difference=float((new-saved).abs().max()),
                 folds=checks,W4_label_negative_control=negative,
                 scope='One WM239A study. W3 labels from two other numbers calibrate a single ON contrast; the two OFF operators extrapolate from one training mean edge. Within-number culture continuity is unverified.',
                 verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    args.out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('panel','run','out'):parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--source',type=Path);parser.add_argument('--broad',action='store_true')
    main(parser.parse_args())
