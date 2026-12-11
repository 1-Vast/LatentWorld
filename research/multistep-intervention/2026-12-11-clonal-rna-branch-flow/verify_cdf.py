"""Replay WM989 two-suffix empirical CDF diagnostics from per-cell UMI counts."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from make_halves import load_cells


def close(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-9,atol=3e-11)


def check_table(ours, path, keys, fields):
    old=pd.read_csv(path).sort_values(keys).reset_index(drop=True)
    new=ours.sort_values(keys).reset_index(drop=True)
    assert not old.duplicated(keys).any() and not new.duplicated(keys).any()
    pd.testing.assert_frame_equal(old[keys],new[keys],check_dtype=False)
    close(old[fields],new[fields])
    return float(np.abs(old[fields].to_numpy()-new[fields].to_numpy()).max())


def main(args):
    u=pd.read_csv(args.cells/'groups.tsv',sep='\t');cells=pd.read_csv(args.cells/'cells.tsv',sep='\t')
    genes=np.asarray((args.cells/'genes.txt').read_text(encoding='utf-8-sig').splitlines())
    lib,clone=u.library.to_numpy(),u.clone.to_numpy(); keys=['library','clone']
    assert not u.duplicated(keys).any() and cells.cell_id.is_unique
    gi=u.set_index(keys).index.get_indexer(cells.set_index(keys).index)
    assert (gi>=0).all();np.testing.assert_array_equal(np.bincount(gi),u.n)
    n=len(u);groups=[np.flatnonzero(gi==i) for i in range(n)]
    ids=cells.cell_id.to_numpy();membership=pd.read_csv(args.halves/'cell_halves.tsv.gz',sep='\t').set_index('cell_id')
    assert membership.index.is_unique and set(ids)==set(membership.index)
    membership=membership.loc[ids].reset_index();pd.testing.assert_frame_equal(membership[keys],cells[keys])
    archive=json.loads((args.halves/'extraction.json').read_text());sides=[]
    for seed in range(5):
        side=membership[f'split_{seed:03d}'].map({'A':0,'B':1}).to_numpy(np.int8)
        for gr in groups:
            ix=sorted(gr,key=lambda i:(sha256(seed.to_bytes(4,'big')+ids[i].encode()).digest(),ids[i]))
            np.testing.assert_array_equal(side[ix],np.arange(len(ix))%2)
        assert sha256(side.tobytes()).hexdigest()==archive['splits'][seed]['membership_sha256']
        sides.append(side)
    X=load_cells(args.cells,len(cells),len(genes));depth=np.asarray(X.sum(1)).ravel();assert (depth>0).all()
    membership_matrix=sparse.csr_matrix((np.ones(len(cells),dtype=np.int64),(gi,np.arange(len(cells)))),shape=(n,len(cells)))
    bulk=(membership_matrix@X).tocsr().astype(float);scale=1e4/np.asarray(bulk.sum(1)).ravel()
    bulk.data=np.log1p(bulk.data*np.repeat(scale,np.diff(bulk.indptr)))
    actions=('cis','cocl2','dabtram');source=np.flatnonzero(np.isin(lib,actions)&(u.n>=2))
    order=sorted(set(clone),key=lambda c:sha256(c.encode()).digest());partition={c:i%5 for i,c in enumerate(order)}
    row={(p,c):i for i,(p,c,nn) in enumerate(zip(lib,clone,u.n)) if nn>=2}
    states=('plain_A','plain_AB','branch_A','branch_AB');records=[];folds=[]
    for fold in range(5):
        with (np.load(args.strict/'seen'/f'fold_{fold}.npz',allow_pickle=False) as f,
              np.load(args.cdf/f'readout_{fold}.npz',allow_pickle=False) as r):
            train=np.array([s for s in source if partition[clone[s]]!=fold]);held=np.setdiff1d(source,train)
            train_cells=np.flatnonzero(np.isin(gi,train));held_clones={c for c in clone if partition[c]==fold}
            assert set(cells.clone.to_numpy()[train_cells]).isdisjoint(held_clones)
            np.testing.assert_array_equal(train,r['train_groups']);np.testing.assert_array_equal(train,f['train_source'])
            np.testing.assert_array_equal(held,f['test_source']);pos=dict(zip(held,range(len(held))))
            _,levels,ct=np.unique(clone[train],return_inverse=True,return_counts=True)
            ranking=np.argsort(-np.asarray(bulk[train].T@(1/(len(ct)*ct[levels]))).ravel(),kind='stable')[:80]
            np.testing.assert_array_equal(ranking,f['panel_index']);cols=ranking[16:]
            np.testing.assert_array_equal(genes[cols],r['target_genes']);np.testing.assert_array_equal(genes[cols],f['targets'])
            expr=np.log1p(1e4*X[:,cols].toarray()/depth[:,None]);center=r['cell_mean'];axes=r['axes']
            means=np.mean([expr[groups[g]].mean(0) for g in train],axis=0);close(means,center)
            # Each training clone-library gets one vote, irrespective of how many cells it contains.
            C=np.mean([(expr[groups[g]]-center).T@(expr[groups[g]]-center)/len(groups[g]) for g in train],axis=0)
            eig=np.linalg.eigvalsh(C);close(axes@axes.T,np.eye(2));close(axes@C,eig[-2:,None]*axes)
            assert (axes[np.arange(2),np.abs(axes).argmax(1)]>0).all()
            projected=(expr-center)@axes.T;thresholds=r['thresholds'];q=np.array([.25,.5,.75]);max_violation=0.
            for j in range(2):
                tj=thresholds[j];v=projected[train_cells,j]
                assert np.abs(v[:,None]-tj).min(0).max()<1e-10
                lo=np.mean([(projected[groups[g],j,None]<tj).mean(0) for g in train],axis=0)
                hi=np.mean([(projected[groups[g],j,None]<=tj).mean(0) for g in train],axis=0)
                max_violation=max(max_violation,float(np.max(lo-q)),float(np.max(q-hi)))
            assert max_violation<1e-9, 'Threshold outside training-only weighted quantile interval'
            events=projected[:,:,None]<=thresholds
            halves=np.full((5,2,n,2,3),np.nan)
            for seed,side in enumerate(sides):
                for g,ids_g in enumerate(groups):
                    for s in (0,1):
                        ii=ids_g[side[ids_g]==s]
                        if len(ii):
                            halves[seed,s,g]=events[ii].mean(0)
            eligible=0
            for prefix in actions:
                routes=[prefix+'to'+a for a in actions if prefix+'to'+a in set(lib)]
                for left,right in combinations(routes,2):
                    pair=left+'__'+right
                    matched=[(t,row[left,clone[t]],row[right,clone[t]]) for t in held if lib[t]==prefix and
                             (left,clone[t]) in row and (right,clone[t]) in row]
                    if matched:
                        np.testing.assert_array_equal(np.array(matched),f[pair+'_test'])
                    eligible+=len(matched)*(len(matched)-1)//2
                    for (x,l1,r1),(y,l2,r2) in combinations(matched,2):
                        vL=halves[:,:,l1]-halves[:,:,l2];vR=halves[:,:,r1]-halves[:,:,r2]
                        def cross(v):
                            return np.einsum('sij,sij->s',v[:,0],v[:,1])/6
                        left_cost,right_cost,interaction=cross(vL),cross(vR),cross(vL-vR)
                        assert np.isfinite(interaction).all()
                        for name in states:
                            z=f[name+'_cut'];diff=z[pos[x]]-z[pos[y]];distance=float(diff@diff)
                            for seed in range(5):
                                records.append((fold,pair,prefix,clone[x],clone[y],seed,name,distance,
                                    left_cost[seed],right_cost[seed],interaction[seed]))
            folds.append(dict(fold=fold,train_groups=len(train),train_cells=len(train_cells),held_sources=len(held),
                              pair_instances=eligible,max_weighted_quantile_violation=max_violation))
    key=['fold','pair','first','c','d','seed','state'];fields=['distance','first_arm','second_arm','interaction']
    pairs=pd.DataFrame(records,columns=key+fields);pair_diff=check_table(pairs,args.cdf/'all_pairs.csv',key,fields)
    unit=['fold','pair','first','seed','state'];cols=['near','far','near_int','far_int'];blocks=[]
    for k,g in pairs.groupby(unit):
        nside=len(g)//2
        if not nside or g.distance.nunique()==1:
            continue
        z=g.sort_values(['distance','c','d']);near=z.iloc[:nside];far=z.iloc[-nside:]
        blocks.append((*k,len(z),nside,near[['first_arm','second_arm']].to_numpy().mean(),
                       far[['first_arm','second_arm']].to_numpy().mean(),near.interaction.mean(),far.interaction.mean()))
    b=pd.DataFrame(blocks,columns=unit+['total_pairs','selected']+cols)
    bd=check_table(b,args.cdf/'blocks.csv',unit,['total_pairs','selected']+cols)
    ref=json.loads((args.cdf/'summary.json').read_text());assert sum(z['pair_instances'] for z in folds)==ref['eligible_pair_instances']
    assert set(ref['stats'])==set(states);macro_delta=0.
    for (name,seed),g in b.groupby(['state','seed']):
        s=ref['stats'][name][str(seed)];path=g.groupby('pair')[cols].mean();mean=path.mean()
        assert s['fold_path_blocks']==len(g) and s['path_pairs']==len(path) and s['selected_each_side']==int(g.selected.sum())
        assert s['far_above_near']==int((path.far>path.near).sum()) and set(s['per_path'])==set(path.index)
        for ctx,v in path.iterrows():
            close(v.to_numpy(),[s['per_path'][ctx][field] for field in cols])
        saved=[s[field] for field in cols];close(mean.to_numpy(),saved)
        macro_delta=max(macro_delta,float(np.max(np.abs(mean.to_numpy()-saved))))
    assert all(set(ref['stats'][name])=={str(i) for i in range(5)} for name in states) and len(b.groupby(['state','seed']))==20
    receipt=dict(verified=True,folds=folds,cells=len(cells),seeds=5,cut_state_budgets=len(states),
                 held_clone_pair_instances=sum(z['pair_instances'] for z in folds),individual_rows=len(pairs),block_rows=len(b),
                 max_pair_difference=pair_diff,max_block_difference=bd,max_summary_difference=macro_delta,
                 scope='Independent training-cell covariance, weighted quantile intervals, five disjoint within-group cell splits and signed cross-half scores. Four named state budgets reuse the saved cut. Splits repeat measurements from one parent tree.')
    args.out.write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('cells','halves','strict','cdf','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    main(parser.parse_args())
