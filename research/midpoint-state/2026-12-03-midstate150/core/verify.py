"""Read raw measurements and score stored out-of-fold predictions without using the fitting API."""
from collections import defaultdict
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np

ROOT=Path('/root/autodl-tmp')
PANEL=ROOT/'lcw_stage3_evidence_20261202c/inputs/eval-panel.npz'


def err(y,p):
    return np.sqrt(((y-p)**2).mean(-1))


def describe(rows):
    ids=sorted(rows)
    a=np.array([np.mean(rows[i]) for i in ids])
    return dict(n=len(a),mean=float(a.mean()))


def diffs(rows, tag, baseline):
    both=sorted(set(rows[tag]) & set(rows[baseline]))
    a=np.array([np.mean(rows[tag][i])-np.mean(rows[baseline][i]) for i in both])
    rng=np.random.default_rng(176)
    means=a[rng.integers(len(a),size=(4000,len(a)))].mean(1)
    return dict(n=len(a),mean=float(a.mean()),better=int((a< -1e-10).sum()),
                tie=int((abs(a)<1e-10).sum()),bootstrap95=np.quantile(means,[.025,.975]).tolist())


def clone():
    raw=np.load(PANEL)
    grouped=defaultdict(lambda:defaultdict(list)); anchors=[]
    for f in range(3):
        p=np.load(f'predictions/test{f}.npz')
        ids=p['ids']
        assert not set(p['train'])&set(ids)
        ix=np.array([np.flatnonzero(raw['clone']==k)[0] for k in ids])
        y=raw['x'][ix,3]-raw['x'][ix,4]
        np.testing.assert_array_equal(p['y'],y)
        good=(raw['count'][ix,1:3]>0).all(1)
        m=raw['x'][ix,1]-raw['x'][ix,2]
        for i,k in enumerate(ids):
            k=int(k)
            for tag in ('open','skip','direct','common'):
                grouped[tag][k].append(err(y[i],p[tag][i]))
                if good[i]: grouped[tag+'_matched'][k].append(err(y[i],p[tag][i]))
            for j in range(len(ids)):
                if j!=i:
                    grouped['swapped'][k].append(err(y[i],p['skip'][i]+p['effect'][j]))
                    if good[i] and good[j]:
                        grouped['restart_swapped'][k].append(err(y[i],p['skip'][i]+p['measured'][j]))
            if good[i]:
                grouped['restart'][k].append(err(y[i],p['restart'][i]))
                grouped['mid'][k].append(err(m[i],p['mid'][i]))
                grouped['common_mid'][k].append(err(m[i],p['mean_mid']))
        anchors.append(float(p['collapse']))
    return dict(scores={tag:describe(v) for tag,v in grouped.items()},common=diffs(grouped,'open','common'),
                direct=diffs(grouped,'open','direct'),skip=diffs(grouped,'open','skip'),
                swap=diffs(grouped,'open','swapped'),mid=diffs(grouped,'mid','common_mid'),
                measured_swap=diffs(grouped,'restart','restart_swapped'),linear_collapse=max(anchors))


def menu(y,q):
    a,b=np.triu_indices(len(y),1)
    delta=(y[a]-y[b])-(q[a]-q[b])
    top=np.flatnonzero(np.isclose(q,q.max(),rtol=0,atol=1e-10))
    return dict(rmse=float(np.sqrt(np.mean(delta**2))),regret=float(y.max()-y[top].mean()),
                hit=float(np.mean(np.isclose(y[top],y.max(),rtol=0,atol=1e-10))))


def lung():
    import sys
    folder=ROOT/'lcw_functional_branch30_20261203'
    sys.path.insert(0,str(folder))
    from panel import load
    lines,genes,actions,x,par,mid,groups,_=load(folder)
    rec=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for f,pair in enumerate(itertools.combinations(range(6),2)):
        p=np.load(f'predictions/lung{f}.npz')
        assert set(p['ids'])==set(pair)
        assert not set(p['train']) & set(pair)
        for i,k in enumerate(pair):
            j=1-i
            preds={t:p[t][i] for t in ('open','direct','skip','common')}
            preds['swapped']=p['skip'][i]+p['effect'][j]
            if np.isfinite(p['restart'][i]).all():
                preds['restart']=p['restart'][i]
                for t in ('open','direct','skip','common'):preds[t+'_matched']=p[t][i]
                if np.isfinite(p['measured'][j]).all():
                    preds['restart_matchedswap']=p['restart'][i]
                    preds['restart_swapped']=p['skip'][i]+p['measured'][j]
            for tag,potential in preds.items():
                values=[menu(y,potential[aa]) for gi,_,_,aa,y in groups if gi==k and len(aa)>=2]
                for metric in values[0]:
                    rec[metric][tag][k].append(np.mean([r[metric] for r in values]))
    report={}
    for met,table in rec.items():
        report[met]=dict(scores={k:describe(v) for k,v in table.items()},
                         vs_swap=diffs(table,'open','swapped'),vs_direct=diffs(table,'open','direct'),
                         vs_skip=diffs(table,'open','skip'),vs_common=diffs(table,'open','common'),
                         measured_swap=diffs(table,'restart_matchedswap','restart_swapped'))
    return dict(cells=lines,actions=len(actions),menus=sum(len(r[3])>1 for r in groups),
                pairs=sum(len(r[3])*(len(r[3])-1)//2 for r in groups),metrics=report)


def main():
    log=json.loads(Path('lock.json').read_text())
    checks=0; summary=[]; events=[]
    for fold in log:
        f=fold['fold']; p=np.load(f'predictions/dev{f}.npz'); stats={}
        for tag,base in [('open','origin'),('direct','common')]:
            prior=p[base]
            sigs=set()
            for r in fold['rounds']:
                result=p[f"{tag}_{r['round']}"]
                tr=r[tag]
                e=err(p['truth'],result).mean()
                np.testing.assert_allclose(e,tr['trial'],atol=1e-13)
                np.testing.assert_allclose(err(p['truth'],prior).mean(),tr['prior'],atol=1e-13)
                change=np.max(abs(result-prior))
                np.testing.assert_allclose(change,tr['max_change'],atol=1e-13)
                assert change>1e-11 and (e<tr['prior']-1e-10)==tr['keep']
                sigs.add(hashlib.sha256(result.tobytes()).hexdigest())
                if tr['keep']: prior=result
                checks+=3
            stats[tag]=dict(unique_proposals=len(sigs),keep=sum(r[tag]['keep'] for r in fold['rounds']),
                            initially=float(err(p['truth'],p[base]).mean()),final_score=float(err(p['truth'],prior).mean()))
        summary.append(dict(fold=f,n_xm=fold['n_xm'],n_my=fold['n_my'],n_reliable=fold['n_reliable'],
                            dev_units=len(fold['dev']),**stats))
        events += [dict(fold=f,**r) for r in fold['rounds']]
    result=dict(archive_sha256=hashlib.sha256(PANEL.read_bytes()).hexdigest(),
                lock_sha256=hashlib.sha256(Path('lock.json').read_bytes()).hexdigest(),
                rounds=75,round_numeric_checks=checks,development=summary,clone=clone(),lung=lung())
    for file,o in [('summary.json',result),('rounds.json',events)]:
        Path(file).write_text(json.dumps(o,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
    print('Clones:',result['clone']['scores'])
    print('Lung:',{k:{t:v['mean'] for t,v in s['scores'].items() if t in ('open','skip','swapped','common','direct','restart')} for k,s in result['lung']['metrics'].items()})


if __name__=='__main__':main()
