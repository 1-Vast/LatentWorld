import sys,json
from pathlib import Path
import numpy as np
import query as q

out=Path(sys.argv[1])
rna=json.loads((out/'rna_summary.json').read_text())
actions=json.loads((out/'action_summary.json').read_text())
audit={}
formal=q.ROOT/'lcw_stage1b_routes_20261210/large/temporal/edges.npz'
extfile=q.ROOT/'lcw_stage1b_twenty_20261210/external/hues8_edges.npz'
for study in ('Cuomo','Jerber','HUES8'):
    ext=study=='HUES8'
    with np.load(extfile if ext else formal) as f,np.load(out/(('Cuomo' if ext else study)+'_weights.npz')) as w, np.load(out/(('Cuomo' if ext else study)+'_predictions.npz')) as p:
        panel=w['query'];genes=w['genes']; select=np.arange(32,64)
        valid=(f['source_observed'][:,panel]&f['target_observed'][:,panel]).all(0)
        if ext:select=select[valid[select]]
        g=f['group_id'];trajs=f['trajectory_id'];steps=f['step_index']
        entry='external_' if ext else ''
        group=p[entry+'group'] if ext else p['test_groups']
        y=p[entry+'y'] if ext else p['test_y']
        zs=[]; own=[];maxd=0.
        target=[];sx=f['source_x'][:,:,panel];sv=f['source_valid']; tx=f['target_x'][:,:,panel];tv=f['target_valid']
        for t in sorted(set(trajs)):
            ix=np.flatnonzero(trajs==t);ix=ix[np.argsort(steps[ix])]
            if not ext and (f['background_id'][ix[0]]!=study or f['split'][ix[0]]!='test'):continue
            first=ix[0];bag=sx[first][sv[first]]
            zs.append(bag.mean(0))
            target.append(g[first])
            truth=np.full(y.shape[1:],np.nan)
            # Endpoint for query is measured target at each step, not next edge's remeasurement.
            for h,i in enumerate(ix):
                cells=tx[i][tv[i]]
                truth[h]=cells.mean(0)
            own.append(truth)
        np.testing.assert_array_equal(target,group);matched=np.stack(own)
        assert np.array_equal(np.isnan(matched),np.isnan(y))
        maxd=float(np.nanmax(abs(matched-y)))
        persistence=np.broadcast_to(np.stack(zs)[:,None],y.shape)
        audit[study]={'groups':len(set(group)),'windows':[int(np.isfinite(y[:,s,0]).sum()) for s in range(y.shape[1])],
                 'test_query_rebuild_max_diff':maxd,'tested_genes':len(select),
                 'persistence':q.rscore(persistence,y,group,select,range(y.shape[1]))}
        actual_contrasts={}
        for route in ('open','direct','matched_pca'):
            for kind in (('open','measured') if route=='direct' else ('open','common','skip','swap','measured','restart')):
                value=p[route+'_'+entry+kind]
                scores=q.rscore(value,y,group,select,range(y.shape[1]))
                expected=rna['Cuomo' if ext else study][route]['external' if ext else 'scores'][kind]['held_queries']
                maxd=max(maxd,max(abs(scores[h]-expected[h]) for h in scores))
                actual_contrasts[route+'_'+kind]=scores
        audit[study]['max_error']=maxd
        audit[study]['all_held_scores']=actual_contrasts
        if not ext:
            # Verify donor pairing with every distinct group using individual wrong shifts.
            st=p['open_state_open0'];U=w['open_U'];sd=w['open_sd'];G=w['open_G'];W=w['open_W'];ym=w['open_ym']
            if np.linalg.cond(G)<1e9:
                initial=np.linalg.solve(G.T,st.T).T
                curves={}
                for h in range(y.shape[1]):
                    states=p['open_state_open'+str(h)]
                    errs=[];labs=[];stored=[]
                    for i in range(len(group)):
                        if not np.isfinite(y[i,h,0]):continue
                        idx=np.flatnonzero(group!=group[i]);e=[]
                        for other in np.unique(group[idx]):
                            jj=idx[group[idx]==other]
                            pred=(initial[i]+states[jj]-initial[jj])@W[h]+ym[h]
                            e.append(np.sqrt(((pred[:,select]-y[i,h,select])**2).mean(1)).mean())
                        labs.append(group[i]);errs.append(np.mean(e))
                    curves[str(h+1)]=float(np.mean([np.mean(np.array(errs)[np.array(labs)==label]) for label in set(labs)]))
                audit[study]['wrong_individual_rmse']=curves
for study,v in actions.items():
    with np.load(out/(study+'_predictions.npz')) as p:
        rows=p['rows'];Y=p['measured'];true=Y[rows];errors=[]
        for k,r in v['metrics'].items():
            for menu,idx in [('all',np.arange(Y.shape[-1])),('held',p['held'])]:
                x=p[k][...,idx];t=true[...,idx]; aa,bb=np.triu_indices(len(idx),1);e=x-t
                diff=e[:,0]-e[:,1]
                means=dict(pair=np.sqrt(((e[...,aa]-e[...,bb])**2).mean(-1)).mean(),
                     between=np.sqrt(((diff[...,aa]-diff[...,bb])**2).mean(-1)).mean(),regret=(t.max(-1)-np.take_along_axis(t,x.argmax(-1)[...,None],-1)[...,0]).mean())
                errors.extend(abs(mean-r[menu][m]) for m,mean in means.items())
        audit[study]={'recalculated':len(errors),'max_error':float(max(errors)),'same_full_menu_as_matched_pca':int((p['open/open'].argmax(-1)==p['matched_pca/open'].argmax(-1)).sum())}
ledger=json.loads((out/'rna_ledger.json').read_text())+json.loads((out/'action_ledger.json').read_text())
assert [v['round'] for v in ledger]==list(range(1,61))
(out/'ledger.json').write_text(json.dumps(ledger,indent=1))
(out/'verification.json').write_text(json.dumps(audit,indent=1))

