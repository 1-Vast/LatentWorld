"""Independent scalar scoring, fit replay and candidate attribution by biological unit."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from rna import SOURCE
from combinations import SOURCE as FUNCTION


def read_rna_metrics(pred, ids, source):
    labels=source['drug'][ids]
    genes=pred.shape[1]
    sums=np.square(pred-source['y'][ids]).sum(axis=1)
    per_drug={key:float(np.sqrt(sums[labels==key]/genes).mean()) for key in sorted(set(labels))}
    return float(sum(per_drug.values())/len(per_drug)),per_drug


def empirical_delta(a,b):
    keys=sorted(a)
    v=np.array([a[k]-b[k] for k in keys])
    sample=np.random.default_rng(511).choice(v,(10000,len(v)),replace=True).mean(1)
    return dict(n=len(v),mean=float(v.mean()),lower=float(np.quantile(sample,.025)),
        upper=float(np.quantile(sample,.975)),better=int(np.sum(v<-1e-12)),
        equal=int(np.sum(abs(v)<=1e-12)))


def main():
    source=np.load(SOURCE)
    raw=np.load(FUNCTION); true=raw['rep'].mean(-1)
    d=np.load('results/combo.npz')
    base=Path('results'); dup=Path('repeat')
    summary=json.loads((base/'summary.json').read_text())
    compared=0
    for path in sorted(base.glob('*.npz')):
        a=np.load(path); b=np.load(dup/path.name)
        assert set(a.files)==set(b.files)
        for key in a.files:
            np.testing.assert_equal(a[key],b[key])
            compared+=1
    poison=np.load('poison/combo.npz')
    for key in ('common','direct','direct_full','open','skip','swap'):
        np.testing.assert_equal(poison[key],d[key])
    errors=[]; units={}; rows=d['test']
    for name in ('common','direct','direct_full','open','skip','swap','restart'):
        values=defaultdict(list)
        for i,row in enumerate(rows):
            v=d[name][i]; sel=np.flatnonzero(np.isfinite(v))
            best=np.array([j for j in sel if abs(v[j]-max(v[sel]))<=1e-10])
            cost=max(true[row,sel])-sum(true[row,best])/len(best)
            values[row].append(cost)
        group=defaultdict(list)
        for row,vs in values.items(): group[raw['ids'][row]].append(np.mean(vs))
        units[name]={k:float(np.mean(v)) for k,v in group.items()}
        errors.append(abs(np.mean(list(units[name].values()))-summary['combinations'][name]['regret']))
    chain=np.load(base/'chain-pred.npz')
    for name,expected in summary['chain'].items():
        val,_=read_rna_metrics(chain[name],chain['q'],source)
        errors.append(abs(val-expected))
    rna=np.load(base/'rna-pred.npz'); info={}
    for regime, scores in summary['rna'].items():
        all_unit={}
        for name,expected in scores.items():
            val,per=read_rna_metrics(rna[regime+'_'+name],rna['rows'],source)
            errors.append(abs(val-expected['rmse']))
            all_unit[name]=per
        info[regime]={ref:empirical_delta(all_unit['shared'],all_unit[ref])
                      for ref in ('vehicle','direct','additive')}
    native={}
    native_r=Path('native-out')
    if (native_r/'pred.npz').is_file():
        nd=np.load(native_r/'pred.npz'); rows=nd['rows']; per_method={}
        for name in nd.files:
            if name=='rows':continue
            arr=nd[name]
            assert np.isfinite(arr).all()
            val,per=read_rna_metrics(arr,rows,source); per_method[name]=per
            ids=defaultdict(list); k,dd,rep,bg=(source[key][rows] for key in ('drug','dose','rep','bg'))
            for i,key in enumerate(zip(k,dd,rep,bg)):ids[key].append(i)
            err=arr-source['y'][rows]
            contrasts=defaultdict(list)
            for (drug,dose,replicate,line),ii in ids.items():
                for line2 in sorted(set(bg)):
                    jj=ids.get((drug,dose,replicate,line2))
                    if line2>line and jj:
                        delta=err[ii].mean(0)-err[jj].mean(0)
                        contrasts[drug].append(float(np.sqrt(delta@delta/len(delta))))
            native[name]=dict(rmse=val,contrast=float(np.mean([np.mean(a) for a in contrasts.values()])),
                lines={str(g):read_rna_metrics(arr[bg==g],rows[bg==g],source)[0] for g in np.unique(bg)})
        n_sample=[]
        for p in native_r.glob('placement*.npz'):
            q=np.load(p); keep=q['rows'].ravel(); test=q['test']
            assert set(source['drug'][keep]).isdisjoint(source['drug'][test])
            assert set(source['bg'][keep]).isdisjoint(source['bg'][test])
            n_sample.append(len(np.unique(keep)))
        native.update(folds=len(n_sample),unique_sampling_range=[min(n_sample),max(n_sample)],
                      paired={k:empirical_delta(per_method['lowrank-1'],per_method[k]) for k in ('vehicle','direct','native-0','mlp-1')})
    assert max(errors)<1.e-12
    receipt=dict(source_replayed_scores=len(errors),max_error=float(max(errors)),
            reproduced_arrays=compared,holdout_label_checks=6,
            chla_open_minus={k:empirical_delta(units['open'],units[k]) for k in ('common','skip','swap','direct_full')},
            sciplex_shared_minus=info,native=native)
    Path('verification.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt['reproduced_arrays'],receipt['max_error'])


if __name__=='__main__':
    main()
