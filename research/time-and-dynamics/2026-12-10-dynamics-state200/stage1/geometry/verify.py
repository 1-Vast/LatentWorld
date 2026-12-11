"""Evaluate serialized forecasts by joining original timestamps, windows, and valid RNA cells."""
from pathlib import Path
import json,numpy as np
ROOT=Path('out')
records=np.load(ROOT/'forecasts.npz'); sums=json.loads((ROOT/'summary.json').read_text());ledger=json.loads((ROOT/'ledger.json').read_text());sg=json.loads((ROOT/'sensitivity.json').read_text());sx=np.load(ROOT/'sensitivity_predictions.npz');p=np.load('static/pool.npz')
panel=p['panel'];deltas=[];counts={};con=[r['round'] for r in ledger];assert con==list(range(51,101))
st,rows,don=p['study'],p['rows'],p['donor']
for name in set(st):
    rr=rows[st==name];m=np.load(f'/root/autodl-tmp/lcw_corpora_20261204/large/static/{name}.npz')
    train=m['cell_rows'][m['split']=='train'];assert len(np.unique(rr))==len(rr) and np.isin(rr,train).all()
def check(e,g,ref):
    stat={k:np.mean(np.asarray(e)[g==k]) for k in set(g)};deltas.append(abs(np.mean(list(stat.values()))-(ref['mean'] if isinstance(ref,dict) else ref)))
    if isinstance(ref,dict):
        for k,val in stat.items():deltas.append(abs(ref['groups'][k]-val))
for dest,k in [('Cuomo','/root/autodl-tmp/lcw_stage1b_routes_20261210/large/temporal/edges.npz'),('Jerber','/root/autodl-tmp/lcw_stage1b_routes_20261210/large/temporal/edges.npz'),('HUES8','/root/autodl-tmp/lcw_stage1b_twenty_20261210/external/hues8_edges.npz')]:
    with np.load(k) as f:
        y=f['target_x'][:,:,panel];m=f['target_valid'];gr=f['group_id'];r=f['split'];dt=f['elapsed_hours'];t=f['source_time_hours']
        means=np.stack([np.quantile(row[valid], [.1,.3,.5,.7,.9],axis=0).T.flatten() for row,valid in zip(y,m)])
        sid=f['trajectory_id'];c=f['background_id'];stp=f['step_index']
        for g in ('group_id','source_canonical_donor_id'):
            if g in f.files:
                assert not (set(f[g][r=='train'])&set(f[g][r=='test']))
        for d in (1,2,3):
            idx=f'{dest}_{d}_windows'
            if idx not in records:continue
            w=records[idx];ii,jj=w[:,0],w[:,-1];g=gr[ii];truth=means[jj];assert (r[ii]=='test').all()
            counts[f'{dest}_{d}']={'windows':len(w),'groups':len(set(g)),'segment_hours':np.unique(dt[w],axis=0).tolist()}
            for key,ref in sums['results'].items():
                if not key.startswith(f'{dest}_{d}_'):continue
                if key.endswith('_swap'):
                    e=[np.mean(np.linalg.norm(records[key+str(n)]-truth[n],axis=1)/np.sqrt(160)) for n in range(len(w))]
                else:e=np.linalg.norm(records[key]-truth,axis=1)/np.sqrt(160)
                check(e,g,ref)
            if d==2:
                for key,ref in sums['curve'].items():
                    if key.startswith(dest+'_'):check(np.linalg.norm(records['curve_'+key]-truth,axis=1)/np.sqrt(160),g,ref)
            for key,ref in sg['scores'].items():
                if key.startswith(dest+'_') and d==((3 if dest=='Cuomo' else 2) if '_heldclock_' in key else 2):
                    check(np.linalg.norm(sx[key]-truth,axis=1)/np.sqrt(160),g,ref)
        if dest!='HUES8':
            win=[]
            for name in sorted(set(sid[(r=='val')&(c==dest)])):
                ix=np.flatnonzero(sid==name);ix=ix[np.argsort(stp[ix])];win+=list(zip(ix[:-1],ix[1:]))
            w=np.asarray(win)
            for rec in ledger:
                for typ in ('geo','no','direct'):
                    arr=records[f"dev_{rec['round']}_{typ}_{dest}"]
                    check(np.linalg.norm(arr-means[w[:,1]],axis=1)/np.sqrt(160),gr[w[:,0]],rec['development'][typ]['scores'][dest])
rec={'scores':len(deltas),'max_error':float(max(deltas)),'verified_static_rows':len(rows),'trajectory_history':counts,'ledger_rounds':con,'validated_50_candidates_each':['geo','no','direct']};assert max(deltas)<1e-10
(ROOT/'verification.json').write_text(json.dumps(rec,indent=1));print(len(deltas),max(deltas))
