"""Independently replay WM989 shared transitions and untouched-route scores from RNA counts."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd

from verify_wm import equal, gain_equation, hashfile, raw_tables, ridge


def array(x, y):
    np.testing.assert_array_equal(x, y)


def weights(labels):
    _, idx, cnt = np.unique(labels, return_inverse=True, return_counts=True)
    return 1/(len(cnt)*cnt[idx])


def direct_input(labels, suffix, levels, markers, interaction):
    first = (labels[:,None] == levels).astype(float)
    last = (suffix[:,None] == levels).astype(float)
    blocks = [first, last]
    if interaction:
        blocks.append(np.column_stack([x*y for x in first.T for y in last.T]))
    if markers is not None:
        for actions in (first,last):
            blocks.append(np.column_stack([column*gene for column in actions.T for gene in markers.T]))
        blocks.append(markers)
    return blocks


def direct(z, name, blocks, w=None, target=None):
    xs = []
    for i,b in enumerate(blocks):
        center, scale = z[name+f'_x{i}'], z[name+f'_s{i}']
        if w is not None:
            equal(w@b, center)
            sd = np.sqrt(w@(b-center)**2)
            sd[sd < 1e-7] = 1
            equal(sd*np.sqrt(len(blocks)*b.shape[1]), scale)
        xs.append((b-center)/scale)
    x = np.column_stack(xs)
    pred = x@z[name+'_coef']+z[name+'_bias']
    if w is not None:
        equal(w@target,z[name+'_bias'])
        penalty = 1e-6 if name == 'additive' else .1
        equal(x.T@(w[:,None]*(target-pred)), penalty*z[name+'_coef'])
    return pred


def verify_fold(f, held, k, data, records, decomposition):
    lib,clones,genes,part,source,edges,pairs,counts = data
    tr,te = source[part[source]!=k],source[part[source]==k]
    levels=np.unique(lib[tr]); te=te[np.isin(lib[te],levels)]
    keypos={int(s):j for j,s in enumerate(te)}
    array(f['held_route'],held);array(f['train_source'],tr);array(f['test_source'],te)
    array(f['prefix_names'],levels);array(f['test_clone'],clones[te]);array(f['test_first'],lib[te])
    assert set(clones[tr]).isdisjoint(clones[te])
    allowed={r:e[part[e[:,0]]!=k] for r,e in edges.items() if r!=held}
    allowed={r:e for r,e in allowed.items() if len(e)>=2}
    learn=np.row_stack(list(allowed.values()))
    array(learn[:,0],f['train_start_rows']);array(learn[:,1],f['train_target_rows'])
    rs,re=learn.T
    array(clones[rs],clones[re]);array(lib[re],f['train_route']);assert held not in lib[re]
    assert set(clones[re]).isdisjoint(clones[te])
    wc=weights(clones[tr]); wr=weights(lib[re]); suffix=np.array([r.split('to')[1] for r in lib[re]])
    rank=np.argsort(-np.asarray(counts[tr].T@wc).ravel(),kind='stable')[:80]
    array(f['panel_index'],rank);array(f['panel_A'],genes[rank[:16:2]])
    array(f['panel_B'],genes[rank[1:16:2]]);array(f['targets'],genes[rank[16:]])
    raw=counts[:,rank].toarray(); G=raw[:,16:]
    pmean={p:raw[tr[lib[tr]==p]].mean(0) for p in levels}
    equal(f['prefix_means'],np.stack([pmean[p] for p in levels]))
    group_means=np.array([pmean[p][16:] if p in pmean else G[allowed[p][:,1]].mean(0) for p in f['mean_fit_groups']])
    array(f['mean_fit_groups'],[*levels,*allowed]);equal(f['mean_fit_vectors'],group_means)
    mu=group_means.mean(0);equal(f['readout_mean'],mu)
    _,s,vt=np.linalg.svd(group_means-mu,full_matrices=False)
    M=f['mean_basis'];equal(M@M.T,vt[:3].T@vt[:3]);equal(s,f['mean_singular_values'])
    residual=np.zeros_like(raw)
    for p in levels:
        residual[lib==p]=raw[lib==p]-pmean[p]
    a,b,g=residual[:,:16:2],residual[:,1:16:2],residual[:,16:]
    equal(raw[te,:16:2],f['measured_A']);equal(raw[te,1:16:2],f['measured_B']);equal(G[te],f['measured_cut'])
    gain_equation(f,'B_given_A',a[tr],b[tr],wc)
    innov=b-ridge(f,'B_given_A',a)
    C=(g[tr]*wc[:,None]).T@g[tr]; equal(C,f['within_prefix_covariance'])
    W=f['whitening']; equal(W,W.T);assert np.linalg.eigvalsh(W).min()>0
    equal(W@(C+max(.1*np.trace(C)/64,1e-8)*np.eye(64))@W,np.eye(64))
    static=W@C@C@W; static/=max(np.trace(static),1e-12);equal(static,f['static_metric'])
    future=np.zeros_like(C); valid=set()
    for pair,trip in pairs.items():
        e=trip[part[trip[:,0]]!=k]
        if len(e)<2 or not set(pair.split('__'))<=set(allowed):
            continue
        valid.add(pair);x,y=G[e[:,0]],G[e[:,1]]-G[e[:,2]]
        array(f['constraint_sources_'+pair],e[:,0]);array(f['constraint_targets_'+pair],e[:,1:])
        cross=W@((x-x.mean(0)).T@(y-y.mean(0))/len(e));future+=cross@cross.T
    assert {n.removeprefix('constraint_sources_') for n in f if n.startswith('constraint_sources_')}==valid
    assert {n.removeprefix('constraint_targets_') for n in f if n.startswith('constraint_targets_')}==valid
    future/=max(np.trace(future),1e-12);equal(future,f['future_metric'])
    donor=np.full(len(te),-1,int)
    for p in levels:
        idx=sorted(np.flatnonzero(lib[te]==p),key=lambda j:sha256(clones[te[j]].encode()).digest())
        if len(idx)>1:
            donor[idx]=np.roll(idx,1)
    array(donor,f['donor_index']); observed=donor>=0
    prefixes=np.array([pmean[p][16:] for p in lib[te]])
    states={}; operators={}; decoders={}
    for tag,metric in [('plain',static),('branch',static+future)]:
        D=f[tag+'_decoder']; decoders[tag]=D;equal(D.T@D,np.eye(7));equal(D[:,:3],M)
        _,v=np.linalg.eigh(metric);U=np.linalg.qr(W@v[:,-4:])[0]
        U=np.linalg.qr(U-M@(M.T@U))[0];equal(D[:,3:]@D[:,3:].T,U@U.T)
        z=(G-mu)@D;prior=(prefixes-mu)@D
        gain_equation(f,tag+'_A',a[tr],g[tr]@D,wc)
        da=ridge(f,tag+'_A',a)
        gain_equation(f,tag+'_B',innov[tr],g[tr]@D-da[tr],wc)
        db=ridge(f,tag+'_B',innov)
        sa=np.full_like(prior,np.nan);sb=sa.copy(); ix=te[donor[observed]]
        sa[observed]=prior[observed]+da[ix];sb[observed]=prior[observed]+da[te[observed]]+db[ix]
        states[tag]={'0':prior,'A':prior+da[te],'AB':prior+da[te]+db[te],'swap_A':sa,'swap_B':sb}
        for budget,start in states[tag].items():
            equal(start,f[tag+'_'+budget+'_cut'])
        for act in np.unique(suffix):
            keep=suffix==act;w=weights(lib[re[keep]]);x,y=z[rs[keep]],z[re[keep]]
            mx,my=w@x,w@y;v=w@(x-mx)**2;c=w@((x-mx)*(y-my));lam=max(.1*v.mean(),1e-7)
            rho=np.clip((c+lam*np.exp(-1))/(v+lam),np.exp(-4),1.)
            shift=my-rho*mx;operators[tag,act]=(rho,shift)
            equal(f[tag+'_'+act+'_rho'],rho);equal(f[tag+'_'+act+'_shift'],shift)
    direct_markers={'direct_0':None,'direct_A':raw[:,:16:2],'direct_AB':raw[:,:16],'additive':None}
    for name,m in direct_markers.items():
        blocks=direct_input(lib[rs],suffix,levels,None if m is None else m[rs],name!='additive')
        direct(f,name,blocks,wr,np.column_stack((G[re],G[re]-G[rs])))

    def add(metric,ctx,method,rows,pred,truth,origin=0.):
        keep=np.isfinite(pred).all(1)
        rows,pred,truth=rows[keep],pred[keep],truth[keep]
        for i,err in zip(rows,np.mean((pred-truth)**2,axis=1)):
            records.append((held,k,metric,ctx,method,clones[i],float(err)))
        if method=='branch_AB':
            D=decoders['branch']; floor=origin+((truth-origin)@D)@D.T
            orth=((floor-truth)**2).mean(1); inside=((floor-pred)**2).mean(1)
            err=((pred-truth)**2).mean(1);equal(err,orth+inside)
            for i,u,v0,v1 in zip(rows,err,orth,inside):
                decomposition.append((held,k,metric,ctx,clones[i],float(u),float(v0),float(v1)))

    predictions={}
    for r,edges_r in edges.items():
        act=r.split('to')[1]
        if ('branch',act) not in operators:
            assert r+'_test' not in f;continue
        test=edges_r[np.isin(edges_r[:,0],te)];src,end=test.T
        array(test,f[r+'_test']);idx=np.array([keypos[i] for i in src],int)
        truth=G[end];diff=truth-G[src];equal(truth,f[r+'_truth']);equal(diff,f[r+'_actual_change'])
        pred={}
        for tag,D in decoders.items():
            rho,bias=operators[tag,act];sr=np.sqrt(rho);bhalf=bias/(1+sr)
            # Two applications of this affine square root compose to rho*z+bias, including rho=1.
            for budget,S in states[tag].items():
                name=tag+'_'+budget;start=S[idx];half=start*sr+bhalf;terminal=half*sr+bhalf
                equal(half,f[r+'_'+name+'_day14']);equal(terminal,f[r+'_'+name+'_endstate'])
                pred[name]=(mu+terminal@D.T,(terminal-start)@D.T)
            pred[tag+'_oracle_projection']=(mu+(truth-mu)@D@D.T,diff@D@D.T)
        for name,m in direct_markers.items():
            blocks=direct_input(lib[src],np.full(len(src),act),levels,None if m is None else m[src],name!='additive')
            pred[name]=np.hsplit(direct(f,name,blocks),2)
        pred['zero_change']=(np.full_like(truth,np.nan),np.zeros_like(diff))
        for name,(y,dy) in pred.items():
            equal(y,f[r+'_'+name+'_endpoint']);equal(dy,f[r+'_'+name+'_change'])
            if held in ('seen',r):
                add('endpoint',r,name,src,y,truth,mu);add('change',r,name,src,dy,diff)
        predictions[r]=(dict(zip(src,range(len(src)))),pred)
    for ctx,trip in pairs.items():
        ra,rb=ctx.split('__');test=trip[np.isin(trip[:,0],te)]
        if held not in ('seen',ra,rb) or not len(test) or not {ra,rb}<=set(predictions):
            assert ctx+'_test' not in f;continue
        array(test,f[ctx+'_test']);s,i,j=test.T
        assert (clones[s]==clones[i]).all() and (clones[s]==clones[j]).all()
        truth=G[i]-G[j];equal(truth,f[ctx+'_truth'])
        ia,pa=predictions[ra];ib,pb=predictions[rb]
        own_a,own_b=[ia[r] for r in s],[ib[r] for r in s]
        estimates={m:v[0][own_a]-pb[m][0][own_b] for m,v in pa.items() if m!='zero_change'}
        estimates['zero_contrast']=np.zeros_like(truth)
        for name,v in estimates.items():
            equal(v,f[ctx+'_'+name+'_contrast']);add('branch',ctx,name,s,v,truth)
            for one,two in combinations(range(len(s)),2):
                # Two endpoint contrasts share one real cut for each clone; credit each clone once.
                dd=(v[one]-v[two])[None,:];actual=(truth[one]-truth[two])[None,:]
                for row in s[[one,two]]:
                    add('clone_by_branch',ctx,name,np.array([row]),dd,actual)


def check_scores(subset, reference):
    grouped=subset.groupby(['held','route','clone','metric','method']).mse.mean().groupby(
        ['route','clone','metric','method']).mean().rename('mse').reset_index()
    assert set(reference)==set(grouped.metric.unique())
    n=0
    for metric,g in grouped.groupby('metric'):
        assert set(reference[metric])==set(g.method)
        for method,z in g.groupby('method'):
            r=reference[metric][method];byroute=z.groupby('route').mse.mean();byclone=z.groupby('clone').mse.mean()
            equal(np.sqrt(byroute.mean()),r['equal_route_rmse']);equal(np.sqrt(byclone.mean()),r['equal_clone_rmse'])
            assert r['clone_routes']==len(z) and r['clones']==len(byclone) and set(byroute.index)==set(r['by_route_rmse'])
            for key,v in byroute.items():
                equal(np.sqrt(v),r['by_route_rmse'][key])
            n+=1
    return n


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('strict','run','groups','counts','genes','routes','gdna','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    args=parser.parse_args();data=raw_tables(args)
    summary=json.loads((args.strict/'summary.json').read_text())
    hashes={k:hashfile(getattr(args,k)) for k in ('groups','counts','genes','routes')}
    assert hashes==summary['raw_sha256'] and summary['input_units_sha256']==hashfile(args.run/'units.npz')
    assert summary['rank']==7 and summary['clock_days']==28
    scenarios=['seen',*data[5]];expected={args.strict/s/f'fold_{i}.npz' for s in scenarios for i in range(5)}
    assert set(args.strict.glob('*/fold_*.npz'))==expected and len(expected)==45
    records=[]; decomposed=[]
    for scenario in scenarios:
        for fold in range(5):
            with np.load(args.strict/scenario/f'fold_{fold}.npz',allow_pickle=False) as z:
                verify_fold(dict(z),scenario,fold,data,records,decomposed)
        print('Verified',scenario,'five clone folds',flush=True)
    keys=['held','fold','metric','route','method','clone']; frame=pd.DataFrame(records,columns=keys+['mse'])
    archived=pd.read_csv(args.strict/'unit_losses.csv')
    assert len(archived)==len(frame)
    # The ordinal within a clone may change when a comparison is enumerated in reverse.
    sort=keys+['mse']; x=frame.sort_values(sort,ignore_index=True);y=archived.sort_values(sort,ignore_index=True)
    pd.testing.assert_frame_equal(x[keys],y[keys],check_dtype=False);equal(x.mse,y.mse)
    count=check_scores(frame[frame.held=='seen'],summary['seen'])
    count+=check_scores(frame[frame.held!='seen'],summary['globally_held_route'])
    for r,ss in summary['each_held_route'].items():
        count+=check_scores(frame[frame.held==r],ss)
    assert set(summary['each_held_route'])==set(data[5])
    decomp=pd.DataFrame(decomposed,columns=['held','fold','metric','route','clone','total','outside','within'])
    components=['total','outside','within']; contribution={}
    for tag,mask in [('seen',decomp.held=='seen'),('globally_held_route',decomp.held!='seen')]:
        cube=decomp[mask].groupby(['held','metric','route','clone'])[components].mean().groupby(['metric','route','clone']).mean()
        for metric,table in cube.groupby('metric'):
            v=table.groupby('clone').mean().mean(); equal(v.total,v.outside+v.within)
            equal(np.sqrt(v.total),summary[tag][metric]['branch_AB']['equal_clone_rmse'])
            contribution.setdefault(tag,{})[metric]={key:float(v[key]) for key in components}
    from verify_gdna_scores import check_gdna
    receipt=dict(verified=True, strict_fits=len(expected), archive_scope='One biological parent tree; paired retrospective RNA eligibility.',
                 raw_sha256=hashes, strict_summary_sha256=hashfile(args.strict/'summary.json'),
                 strict_unit_loss_rows=len(frame), strict_aggregate_metric_method_combinations=count,
                 branch_AB_equal_clone_mse_decomposition=contribution,
                 component_unit='Squared log1p(CP10k) units. Outside is the decoder projection residual; within is error along its reachable coordinates.',
                 gdna=check_gdna(args.gdna,data), verification_sha256=hashfile(Path(__file__)))
    args.out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    main()
