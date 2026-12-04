"""Fixed held-out split; change the actual number of independent training clones."""
from argparse import Namespace
from hashlib import sha256
import json
import os
from pathlib import Path

import numpy as np
import torch
from experiment import ARMS, run
from score import ridge, rmse

ROOT=Path.cwd()


def subpanel(d,fold,fraction):
    tr=np.flatnonzero(d['fold']!=fold)
    test=np.flatnonzero(d['fold']==fold)
    m=(d['count'][:,1:3]>0).all(1)
    e=(d['count'][:,3:]>0).all(1)
    selected=[]
    for key in np.unique(2*m[tr]+e[tr]):
        rows=np.flatnonzero((2*m+e==key)&(d['fold']!=fold))
        rows=sorted(rows,key=lambda i:sha256(f"efficiency-v1/{d['ids'][i]}".encode()).digest())
        selected.extend(rows[:int(np.ceil(fraction*len(rows)))])
    keep=np.sort(np.r_[selected,test])
    cells=np.isin(d['group'],keep)
    out={key:d[key] for key in ('gene','arms')}
    for key in ('target','count','ids','fold'):
        out[key]=d[key][keep]
    for key in ('values','cell_indices','stage'):
        out[key]=d[key][cells]
    out['group']=np.searchsorted(keep,d['group'][cells])
    assert np.array_equal(out['ids'][out['fold']==fold],d['ids'][test])
    return out,len(selected)


def measure(folder,d,fold):
    test=np.flatnonzero(d['fold']==fold)
    train=np.flatnonzero((d['fold']!=fold)&(d['count'][:,3:5]>0).all(1))
    endmask=(d['count'][test,3:5]>0).all(1)
    ids=test[endmask]
    target=d['target']
    diff=target[:,3]-target[:,4]
    ref={'ridge':ridge(target[train,0],diff[train],target[ids,0]),
         'common':np.tile(diff[train].mean(0),(len(ids),1))}
    out={}
    for seed in (71,103):
        preds={**ref}
        for name in ARMS:
            with np.load(folder/'artifacts'/f'{fold}-{seed}-{name}.npz') as a:
                assert np.array_equal(a['clone'][endmask],d['ids'][ids])
                z=a['end'][endmask]
                preds[name]=z[:,0]-z[:,1]
        for name,p in preds.items():
            err=p-diff[ids]
            ps=rmse(err[:,None]-err[None])
            out.setdefault(name+'/branch',[]).append(rmse(err))
            out.setdefault(name+'/interaction',[]).append(ps.sum(1)/(len(ps)-1))
    return {k:np.mean(v,axis=0) for k,v in out.items()}


def main():
    with np.load(ROOT/'cells.npz') as z:
        orig={k:z[k] for k in z.files}
    allmetrics={}; total={}
    for fraction in (.25,.5,1.):
        foldrows=[]; counts=[]
        for fold in range(5):
            if fraction==1.:
                d=orig; n=int((orig['fold']!=fold).sum());folder=ROOT
            else:
                folder=ROOT/'efficiency'/str(fraction)/f'fold-{fold}'
                folder.mkdir(parents=True,exist_ok=True)
                d,n=subpanel(orig,fold,fraction)
                np.savez_compressed(folder/'cells.npz',**d)
                os.chdir(folder)
                try:
                    run(Namespace(out='artifacts',folds=[fold],seeds=[71,103]))
                finally:
                    os.chdir(ROOT)
            foldrows.append(measure(folder,d,fold));counts.append(n)
        metrics={k:float(np.concatenate([e[k] for e in foldrows]).mean()) for k in foldrows[0]}
        allmetrics[str(fraction)]={'scores':metrics,'train_clones':counts}
        for m in ('branch','interaction'):
            diffs=np.concatenate([e['both/'+m]-e['state/'+m] for e in foldrows])
            allmetrics[str(fraction)][m+'_delta']=float(diffs.mean())
        print('fraction',fraction,'counts',counts,'complete scores',metrics,flush=True)
        if fraction==1.:
            main_scores=json.loads((ROOT/'scores.json').read_text())['scored_seed_mean']
            for k,v in metrics.items():
                assert abs(v-main_scores[k])<3e-7,(k,v,main_scores[k])
        (ROOT/'efficiency.json').write_text(json.dumps(allmetrics,indent=2))


if __name__=='__main__':
    main()
