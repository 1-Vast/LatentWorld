"""Frozen Cuomo readout at matching 24-hour intervals in a second source."""
import sys
import json
from pathlib import Path
import numpy as np
from run import Atlas, Predictor, quant


def main(folder, data):
    w=np.load(folder/'weights.npz')
    picked=json.loads((folder/'summary.json').read_text())['full']['Cuomo']
    with np.load(data) as f:
        panel=w['genes']
        mask=f['source_observed'][:,panel].all(0)&f['target_observed'][:,panel].all(0)
        meta={k:f[k] for k in ('source_time_hours','elapsed_hours','group_id','step_index')}
        points=[bag[valid] for bag,valid in zip(f['source_x'][:,:,panel],f['source_valid'])]
        endpoints=[quant(bag[valid]) for bag,valid in zip(f['target_x'][:,:,panel],f['target_valid'])]
    if not mask.all():
        msg={'status':'unscored_missing_input','observed':int(mask.sum()),'missing':np.flatnonzero(~mask).tolist()}
        (folder/'external.json').write_text(json.dumps(msg,indent=2)); print(msg); return
    pairs=[]
    for g in np.unique(meta['group_id']):
        ids=np.flatnonzero(meta['group_id']==g)
        ids=ids[np.argsort(meta['step_index'][ids])]
        pairs.extend(zip(ids[:-1],ids[1:]))
    repeated=np.repeat(mask,5)
    results={}; predictions={}
    atlas=Atlas(w['Cuomo_refcells'])
    for mode in ('common','iso','gated','local','global','wrong','random','direct'):
        direct=mode=='direct'
        a=picked['direct_alpha' if direct else 'alpha']
        tag=f"Cuomo_all_{a}_{'direct' if direct else 'local'}"
        ref=dict(zip(map(tuple,w[tag+'_schedules']),w[tag+'_common']))
        state=w[tag+'_mean'],w[tag+'_scale'],w[tag+'_beta'],ref
        m=Predictor(meta,state,atlas,None)
        gain=picked['direct_gain' if direct else 'gain']
        mix=picked['geometry_mix'] if mode=='gated' else 1.
        errs=[];out=[]
        for i,j in pairs:
            if direct:
                future=m.step(points[i],i,'iso',gain,0,m.h[i]+m.h[j])
            else:
                op='local' if mode=='gated' else mode
                mid=m.step(points[i],i,op,gain,mix)
                future=m.step(mid,j,op,gain,mix)
            y=quant(future)
            out.append(y)
            errs.append(np.sqrt(np.mean((y[repeated]-endpoints[j][repeated])**2)))
        labels=meta['group_id'][np.asarray(pairs)[:,0]]
        by={g:float(np.mean(np.array(errs)[labels==g])) for g in set(labels)}
        predictions[mode]=np.stack(out)
        results[mode]={'score':float(np.mean(list(by.values()))),'groups':by}
    receipt={'observed':int(mask.sum()),'missing':np.flatnonzero(~mask).tolist(),'test_windows':len(pairs),'groups':len(set(labels)),'scores':results}
    np.savez_compressed(folder/'external_predictions.npz',**predictions,pairs=pairs,genes=panel,observed=mask)
    (folder/'external.json').write_text(json.dumps(receipt,indent=2))
    print(receipt)

if __name__=='__main__': main(Path(sys.argv[1]),sys.argv[2])


