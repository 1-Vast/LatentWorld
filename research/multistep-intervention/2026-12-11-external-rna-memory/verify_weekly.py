"""Replay the weekly forecast, early calibration, both week-three ON branches, and reported scores."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd


EARLY=('acute','W1','C2','I2')
END=('C3','I3','C4','I4')


def equal(a,b):
    np.testing.assert_allclose(a,b,rtol=3e-8,atol=3e-9)


def ridge(x,y):
    penalty=.1*np.sum(x*x)/x.shape[1]+1e-8
    return np.linalg.solve(x.T@x+penalty*np.eye(x.shape[1]),x.T@y)


def calibrate(z,projections,kind):
    delta=148/168
    grid=[.5] if kind=='fixed_half' else [1.] if kind=='unit_retention' else np.linspace(.02,1,99)
    rates=[];offset=np.zeros((2,z.shape[1]))
    for P in projections:
        a,b,c,d=z@P;cost=[];intercepts=[]
        for r in grid:
            h=delta if r==1 else (1-r**delta)/(1-r)
            shift=(h*(b-r**delta*a)+(c-r*b))/(h*h+1)
            residual=np.r_[b-r**delta*a-h*shift,c-r*b-shift]
            cost.append(residual@residual+.05*(np.sum((b-a)**2)+np.sum((c-b)**2))*(r-.5)**2)
            intercepts.append(shift)
        ix=int(np.argmin(cost));r=grid[ix];rates.append(r);offset[1]+=intercepts[ix];offset[0]+=d-r*b
    return np.array(rates),offset


def replay(sf,rep,panel,source,fit,loss):
    cond,reps,sym,y=panel; one=lambda c:np.flatnonzero((cond==c)&(reps==rep)).item()
    train=np.flatnonzero(np.isin(cond,EARLY)&(reps!=rep));np.testing.assert_array_equal(train,fit['train_rows'])
    score_names=list(source['targets']);marker_names=list(source['panel_A'])+list(source['panel_B'])
    cnt=Counter(sym);loc={g:i for i,g in enumerate(sym) if g and cnt[g]==1}
    take=[j for j,g in enumerate(score_names) if g in loc];score=[loc[score_names[j]] for j in take]
    marks=[loc[g] for g in marker_names if g in loc];na=sum(g in loc for g in source['panel_A'])
    np.testing.assert_array_equal(fit['score'],score);np.testing.assert_array_equal(fit['marker'],marks)
    assert na==fit['n_a'] and not set(marks)&set(score);np.testing.assert_array_equal(fit['target'],sym[score])
    start,cut,con,off=[one(c) for c in EARLY];cuts=[con,off]
    np.testing.assert_array_equal([fit['start_row'],fit['cut1_row'],*fit['cut2_rows']],[start,cut,con,off])
    # Hide every late value in the input used to reconstruct weights and predictions.
    allowed=np.isin(cond,EARLY); x=np.full((len(reps),len(score)),np.nan);m=np.full((len(reps),len(marks)),np.nan)
    x[allowed]=y[np.ix_(allowed,score)];m[allowed]=y[np.ix_(allowed,marks)]
    truth=y[:,score];cm=np.stack([x[train[cond[train]==c]].mean(0) for c in EARLY]);mu=cm[1];base=cm-mu
    mm=np.stack([m[train[cond[train]==c]].mean(0) for c in EARLY]);mc=mm[1];xx=x[train]-mu;mx=m[train]-mc
    equal(cm,fit['mean_early']);equal(mu,fit['score_mean']);equal(mc,fit['marker_mean'])
    eval_rows={c:np.flatnonzero((cond==c)&(reps==rep)) for c in END}; recorded=set()
    def check(method,budget,p1,p2,targets):
        key=method+'__'+budget;recorded.add(key);equal(fit[key+'_cut1'],p1);equal(fit[key+'_cut2'],p2)
        for s,v in zip(END,targets):equal(fit[key+'_'+s],v)
        for j,w in enumerate((3,4)):
            for arm,h in enumerate('CI'):
                c=h+str(w); where=eval_rows[c]
                if not len(where):continue
                e=targets[2*j+arm]-truth[where.item()]
                for metric,d in [('endpoint',e),('change_after_week1',e-(p1-truth[cut])),
                                 ('change_after_week2',e-(p2[arm]-truth[cuts[arm]]))]:
                    loss.append((sf,rep,w,h,metric,method,budget,float(d@d/len(d))))
            if all(len(eval_rows[h+str(w)]) for h in 'CI'):
                d=(targets[2*j]-targets[2*j+1])-(truth[eval_rows['C'+str(w)].item()]-truth[eval_rows['I'+str(w)].item()])
                loss.append((sf,rep,w,'pair','branch',method,budget,float(d@d/len(d))))
    rng=np.random.default_rng(12011+sf);rand=rng.normal(size=(len(score),3))
    refs={'response3':np.linalg.svd(base,full_matrices=False)[2][:3].T,
          'frozen3':np.linalg.qr(source['mean_basis'][take])[0],
          'frozen7':np.linalg.qr(source['branch_decoder'][take])[0],
          'random3':np.linalg.qr(rand)[0], 'full':np.eye(len(score))}
    cut_effect=0.; ident=0.
    for basis,R in refs.items():
        D=fit[basis+'_D'];k=D.shape[1];equal(D.T@D,np.eye(k));equal(D@D.T,R@R.T)
        z=base@D;diag=np.eye(k);v=z[2]-z[3];v/=np.linalg.norm(v);static=np.linalg.svd(xx@D,full_matrices=False)[2][0]
        random=rng.normal(size=k);random/=np.linalg.norm(random)
        variants={'isotropic':None}
        if basis!='full':variants['future_axis']=v
        if basis=='response3':variants.update(static_axis=static, random_axis=random,fixed_half=None,unit_retention=None)
        H=ridge(xx@D,mx);equal(H,fit[basis+'_H']);gain={n:ridge(mx[:,:n],xx@D) for n in (na,len(marks))}
        for n,g in gain.items():equal(g,fit[basis+f'_gain{n}'])
        for variant,axis in variants.items():
            method=basis+'_'+variant
            if axis is None:Ps=np.array([diag])
            else:
                outer=np.outer(axis,axis);Ps=np.stack((outer,diag-outer))
            equal(fit[method+'_projectors'],Ps);rates,bias=calibrate(z,Ps,variant)
            equal(fit[method+'_rates'],rates);equal(fit[method+'_bias'],bias)
            # Propagate via two independently composed affine half steps.
            def matrices(t):
                values=rates**t; h=np.array([t if r==1 else (1-v0)/(1-r) for r,v0 in zip(rates,values)])
                return np.tensordot(values,Ps,axes=1),np.tensordot(h,Ps,axes=1)
            L,F=matrices(.5); L0,F0=matrices(148/336)
            def advance(q,a,first=False):
                linear,integ=(L0,F0) if first else (L,F); u=bias[a]@integ
                return (q@linear+u)@linear+u
            def update(q,row,n):return q+(m[row,:n]-mc[:n]-(q@H)[:n])@gain[n]
            s0=advance((x[start]-mu)@D,1,True);open_diff=None
            for budget in ('open','cut1_A','cut1_AB','cut2_A','cut2_AB','swap_history','swap_increment','swap_cut2_AB'):
                n=na if budget.endswith('_A') else len(marks)
                q1=update(s0,cut,n) if budget.startswith('cut1') else s0
                if budget=='swap_increment':
                    other=np.flatnonzero((cond=='acute')&(reps==rep%3+1)).item()
                    initial_branch=advance((x[other]-mu)@D,1,True)
                else:initial_branch=q1
                q2=[advance(initial_branch,1),advance(initial_branch,0)]
                if budget=='swap_history':q2=q2[::-1]
                if budget.startswith('cut2') or budget=='swap_cut2_AB':
                    donor_rep=rep if budget!='swap_cut2_AB' else rep%3+1
                    rr=[np.flatnonzero((cond==c)&(reps==donor_rep)).item() for c in ('C2','I2')]
                    q2=[update(q,i,n) for q,i in zip(q2,rr)]
                q3=[advance(q2[0],1),advance(q2[1],1)]
                q4=[advance(q3[0],1),advance(q3[1],0)]
                if budget=='open':
                    equal(fit[method+'_saved_cut1_z'],q1);equal(fit[method+'_saved_cut2_z'],q2)
                    open_diff=q3[0]-q3[1]
                if budget in ('cut1_A','cut1_AB','swap_increment','swap_history'):
                    exp=-open_diff if budget=='swap_history' else open_diff
                    cut_effect=max(cut_effect,float(np.max(np.abs(q3[0]-q3[1]-exp))))
                    equal(q3[0]-q3[1],exp)
                ident=max(ident,float(np.max(np.abs(q3[0]-q3[1]-(q2[0]-q2[1])@L@L))))
                equal(q3[0]-q3[1],(q2[0]-q2[1])@L@L)
                check(method,budget,mu+q1@D.T,mu+np.array(q2)@D.T,mu+np.array(q3+q4)@D.T)
    start1=x[start]+cm[1]-cm[0];dc=cm[2]-mu;di=cm[3]-mu;p2=[start1+dc,start1+di]
    for name,ep in {'last_action':[cm[2],cm[2],cm[2],cm[3]],'additive':[p2[0]+dc,p2[1]+dc,p2[0]+2*dc,p2[1]+dc+di],
                    'carry_history':[p2[0],p2[1],p2[0],p2[1]],'forget_history':[start1]*4}.items():
        check(name,'open',start1,p2,ep)
    for r in (0.,.5,1.):
        for budget in ('open','cut1_A','cut1_AB','cut2_A','cut2_AB'):
            n=na if budget.endswith('_A') else len(marks)
            mprior=m[start]+mc-mm[0];g=ridge(mx[:,:n],xx);p1=start1.copy()
            if budget.startswith('cut1'):p1+=(m[cut,:n]-mprior[:n])@g
            q2=[];q3=[];q4=[]
            for j,idx in enumerate(cuts):
                pred=cm[2+j]+r*(p1-mu)
                if budget.startswith('cut2'):pred+=(m[idx,:n]-mm[2+j,:n]-r*(mprior[:n]-mc[:n]))@g
                q2.append(pred);q3.append(cm[2]+r*(pred-mu));q4.append(cm[2+j]+r*(q3[j]-mu))
            check('direct_r'+str(r),budget,p1,q2,q3+q4)
    assert recorded=={name[:-5] for name in fit if '__' in name and name.endswith('_cut1')}
    return len(recorded),cut_effect,ident


def main(args):
    import weekly_flow

    with np.load(args.panel,allow_pickle=False) as f:
        cond,reps,symbols,title=(f[k] for k in ('condition','rep','gene_symbol','title'))
        counts=f['counts'];assert np.issubdtype(counts.dtype,np.integer) and np.all(counts>=0)
        depth=counts.sum(1,dtype=np.int64);np.testing.assert_array_equal(depth,f['library_size'])
        y=np.log1p(counts*(1e6/depth[:,None]));equal(y,f['log_cpm'])
        clocks,schedule,gsms=(f[k] for k in ('elapsed_hours','weekly_actions','gsm'))
        np.testing.assert_array_equal(np.char.partition(title,'_rep_')[:,2].astype(int),reps)
        assert len(set(gsms))==len(title)==29 and set(zip(cond,reps))=={
            (n,r) for n in (*EARLY,*END,'vector','baseline') for r in (1,2,3) if (n,r)!=('C4',3)}
        for i,c in enumerate(cond):
            seq={'W1':'1','C2':'11','I2':'10','C3':'111','I3':'101','C4':'1111','I4':'1010'}.get(c,'')
            np.testing.assert_array_equal(schedule[i],[int(a) for a in seq]+[-1]*(4-len(seq)))
            assert clocks[i]==(20 if c=='acute' else 168*len(seq))
            if c=='I3':
                assert gsms[i]==f'GSM{3271580+reps[i]}' and 'DrugOn' in title[i] and 'DrugOff' in f['count_column'][i]
            if c in ('C3','I3'):assert schedule[i,2]==1
    src=args.source if (args.source/'fold_0.npz').is_file() else args.source/'seen'
    assert set(args.weekly.glob('source*_rep*.npz'))=={args.weekly/f'source{s}_rep{r}.npz' for s in range(5) for r in (1,2,3)}
    runs=[]; records=[];poisoned=None
    for s in range(5):
        with np.load(src/f'fold_{s}.npz',allow_pickle=False) as source:
            for r in (1,2,3):
                with np.load(args.weekly/f'source{s}_rep{r}.npz',allow_pickle=False) as f:
                    arr=dict(f);runs.append(replay(s,r,(cond,reps,symbols,y),source,arr,records))
                    train=arr['train_rows'];assert (clocks[train]<=336).all() and (reps[train]!=r).all()
                    if (s,r)==(0,1):
                        # Re-execute the producer after changing every late outcome, capture its
                        # entire numerical archive in memory, and check weights AND predictions.
                        copied=y.copy();late=np.flatnonzero(clocks>336)
                        copied[late]+=2+np.arange(len(late))[:,None]/2
                        capture={}
                        with patch.object(weekly_flow.np,'savez_compressed',side_effect=lambda dst,**arrays:capture.update(arrays)):
                            changed=weekly_flow.fold(s,r,(title,reps,symbols,copied),source,args.out.parent)
                        assert set(capture)==set(arr)
                        for key,val in capture.items():
                            if np.asarray(val).dtype.kind in 'biuf':equal(val,arr[key])
                            else:np.testing.assert_array_equal(val,arr[key])
                        original={(x[2],x[3],x[4],x[5],x[6]):x[-1] for x in records if x[:2]==(s,r)}
                        changes=[abs(x[-1]-original[x[2:7]]) for x in changed if x[4]=='branch']
                        assert changes and max(changes)>1e-5
                        poisoned=dict(source_fold=s,held_number=r,altered_late_libraries=len(late),
                                      unchanged_fit_and_prediction_arrays=len(arr),max_changed_branch_score=float(max(changes)))
    keys=['source_fold','rep','week','arm','metric','method','budget']
    frame=pd.DataFrame(records,columns=keys+['mse']).sort_values(keys,ignore_index=True)
    old=pd.read_csv(args.weekly/'unit_losses.csv').sort_values(keys,ignore_index=True)
    assert not frame.duplicated(keys).any();pd.testing.assert_frame_equal(frame[keys],old[keys],check_dtype=False);equal(frame.mse,old.mse)
    ref=json.loads((args.weekly/'scores.json').read_text());combos=set();max_agg=0.
    for ids,g in frame.groupby(['source_fold','week','metric','method','budget']):
        key='/'.join(map(str,ids)); combos.add(key);summary=ref[key]
        # Each number gets one vote; C4 number 3 is absent and only two numbers have a W4 branch contrast.
        v=g.groupby('rep').mse.mean();assert set(map(str,v.index))==set(summary['by_rep_rmse'])
        for j,w in v.items():equal(np.sqrt(w),summary['by_rep_rmse'][str(j)])
        rmse=float(np.sqrt(v.mean()));equal(rmse,summary['rmse']);max_agg=max(max_agg,abs(rmse-summary['rmse']))
    assert combos==set(ref) and poisoned
    assert set(frame.loc[(frame.week==4)&(frame.metric=='branch'),'rep'])=={1,2}
    assert set(frame.loc[(frame.week==3)&(frame.metric=='branch'),'rep'])=={1,2,3}
    result=dict(verified=True,total_libraries=len(title), fits=len(runs), model_budget_replays=sum(v[0] for v in runs),
                unit_rows=len(frame), score_entries=len(combos), max_unit_mse_error=float(np.max(np.abs(frame.mse-old.mse))),
                max_aggregate_rmse_error=max_agg,max_week3_cut1_or_history_swap_identity_error=max(v[1] for v in runs),
                max_week3_common_action_linear_identity_error=max(v[2] for v in runs),late_label_negative_control=poisoned,
                held_week3_branch_numbers=3,held_week4_branch_numbers=2,source_folds=5,
                scope='Group-level weekly RNA. Replicate numbers denote within-condition libraries; lineage across weeks is unknown. The five WM989 source folds reuse the same WM239A libraries.',
                verifier_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('panel','source','weekly','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    main(parser.parse_args())
