"""Score archived predictions in measured log2 microarray units; no training imports."""
from pathlib import Path
from itertools import combinations
from math import comb
import json
import numpy as np

HERE=Path(__file__).resolve().parent
METHODS=('common','cohort','ridge','native','mlp','lowrank','frozen','controller_mlp','controller_attn')


def scores(p,t):
    e=p.astype('float64')-t.astype('float64')
    b=np.stack([e[:,i]-e[:,j] for i,j in combinations(range(4),2)],axis=1)
    pair=b[[0,2]]-b[[1,3]]
    return {key:np.sqrt(np.mean(v*v,axis=-1)).mean(1)
            for key,v in [('endpoint',e),('branch',b),('heterogeneity',pair)]}


def curve(d,n,k,methods):
    full={}
    for m in methods:
        for mode in ('','_swap'):
            rows=[]
            for f in range(3):
                lab=f'f{f}_n{n}_a{k}'
                t=d[lab+'_truth']
                seeds=[scores(d[f'{lab}_{m}_{s}{mode}'],t) for s in (4301,4302)]
                rows.append({metric:(seeds[0][metric]+seeds[1][metric])/2 for metric in seeds[0]})
            fscore={metric:np.concatenate([row[metric] for row in rows]).tolist() for metric in rows[0]}
            full[m+mode]=dict(mean={key:float(np.mean(v)) for key,v in fscore.items()},per_unit=fscore)
    return full


def paired(result):
    out={}
    for b in ('mlp','native','common','ridge','frozen','controller_mlp','controller_attn','lowrank_swap'):
        v=np.array(result['lowrank']['per_unit']['heterogeneity'])-result[b]['per_unit']['heterogeneity']
        w=int((v<0).sum())
        rng=np.random.default_rng(743)
        # Each entire pair is resampled; one pair per cohort and held-out fold.
        ci=np.percentile(rng.choice(v,(10000,len(v))).mean(1),[2.5,97.5]).tolist()
        out[b]=dict(delta=float(v.mean()),wins=w,ci=ci,
            sign_p_one_sided=sum(comb(6,j) for j in range(w,7))/64,per_pair=v.tolist())
    return out


def main():
    results={}
    with np.load(HERE/'predictions.npz') as d:
        for n,k in [(2,4),(4,4),(8,4),(8,3),(8,2)]:
            results[f'{n}_{k}']=curve(d,n,k,METHODS)
        names=d['names']
        groupnames=[names[d[f'f{f}_n8_a4_test']].tolist() for f in range(3)]
    full=results['8_4']
    with np.load(HERE/'within_predictions.npz') as d:
        within=curve(d,8,4,('mlp','lowrank','native'))
    summary=dict(full={m:v['mean'] for m,v in full.items()},within={m:v['mean'] for m,v in within.items()},
                 paired=paired(full),holdout=groupnames,
                 efficiency={k:{m: round(v['mean']['heterogeneity'],8) for m,v in tab.items() if not m.endswith('_swap')}
                             for k,tab in results.items()})
    for name,item in [('summary.json',summary),('per_unit.json',dict(main=results,within=within))]:
        (HERE/name).write_text(json.dumps(item,indent=2))
    for m in METHODS:
        print(m, [round(full[m]['mean'][k],5) for k in ('endpoint','branch','heterogeneity')])
    print('lowrank minus MLP',summary['paired']['mlp'])

if __name__=='__main__':
    main()
