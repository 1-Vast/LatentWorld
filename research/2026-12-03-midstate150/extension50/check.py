"""Independently score the 50 recorded decisions, source contrasts and action menus."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
OUT=HERE/'predictions'
ROOT=Path('/root/autodl-tmp')
ORIG=ROOT/'lcw_stage3_evidence_20261202c/inputs/eval-panel.npz'


def err(p,y): return np.sqrt(np.square(y-p).mean(-1))


def summarize(by_source):
    values={k: {src:float(np.mean(scores)) for src,scores in store.items()} for k,store in by_source.items()}
    summary={k:{'mean':float(np.mean(list(src.values()))),'n':len(src)} for k,src in values.items()}
    comparisons={}
    for base in ('skip','direct','swapped','target_direct','common'):
        if base not in values: continue
        keys=sorted(set(values['open'])&set(values[base])); d=np.array([values['open'][k]-values[base][k] for k in keys])
        indices=np.random.default_rng(713).integers(len(d),size=(4000,len(d)))
        comparisons[base]=dict(diff=float(d.mean()),n=len(d),lower=int(np.sum(d< -1e-10)),
                               ties=int(np.sum(abs(d)<=1e-10)),interval=np.quantile(d[indices].mean(1),[.025,.975]).tolist())
    return dict(scores=summary,open_minus=comparisons)


def development(raw):
    logs=json.loads((HERE/'rounds.json').read_text()); maxdiff=0.; output=[]
    for fold in logs:
        a=np.load(OUT/f'dev{fold["fold"]}.npz'); query=a['ids']; train=fold['train']
        assert not set(query)&set(train)
        ix=[np.where(raw['clone']==n)[0][0] for n in query]; truth=raw['x'][ix,3]-raw['x'][ix,4]
        np.testing.assert_array_equal(a['truth'],truth)
        report={}
        for tag in ('open','direct'):
            prev=a['anchor']; distinct=[]; accepted=[]; diffs=[]
            for rd,record in enumerate(fold['rounds'],151):
                assert record['round']==rd
                trial=a[f'{tag}{rd}']; row=record[tag]
                diff=float(abs(trial-prev).max()); diffs.append(diff); assert diff>1e-10
                bef=float(np.mean(err(prev,truth))); aft=float(np.mean(err(trial,truth)))
                maxdiff=max(maxdiff,abs(bef-row['before']),abs(aft-row['after']),abs(diff-row['max_change']))
                assert (aft < bef-1e-10)==row['keep']; distinct.append(row['raw_sha256'])
                if row['keep']: accepted.append(rd);prev=trial
            assert len(set(distinct))==50
            report[tag]=dict(accepted=accepted,unique=len(set(distinct)),min_proposal_change=min(diffs),
                             initial=float(err(a['anchor'],truth).mean()),retained=float(err(prev,truth).mean()))
        output.append(report)
    return dict(comparisons=50, outer_development_fits=150, max_diff=maxdiff, traces=output)


def clone(raw):
    each=defaultdict(lambda:defaultdict(list)); ids_total=[]
    for fold in range(3):
        a=np.load(OUT/f'clone{fold}.npz'); ids=a['ids']; ids_total.extend(ids.tolist()); assert not set(ids)&set(a['train'])
        for i,g in enumerate(ids):
            row=np.where(raw['clone']==g)[0][0]; t=raw['x'][row,3]-raw['x'][row,4]; np.testing.assert_array_equal(t,a['y'][i]); g=int(g)
            for tag in ('open','skip','direct','common'):
                each[tag][g].append(err(a[tag][i],t))
                if np.isfinite(a['restart'][i]).all():each[tag+'_matched'][g].append(err(a[tag][i],t))
            if np.isfinite(a['restart'][i]).all():each['restart'][g].append(err(a['restart'][i],t))
            for j in range(len(ids)):
                if i==j:continue
                each['swapped'][g].append(err(a['skip'][i]+a['effect'][j],t))
                if np.isfinite(a['restart'][[i,j]]).all():each['restart_swapped'][g].append(err(a['skip'][i]+a['measured'][j],t))
    assert len(set(ids_total))==len(ids_total)==44
    return summarize(each)


def scoremenu(y,p):
    diffs=[(y[i]-y[j])-(p[i]-p[j]) for i,j in combinations(range(len(y)),2)]
    picked=np.isclose(p,p.max(),rtol=0,atol=1e-10)
    return dict(rmse=float(np.sqrt(np.mean(np.square(diffs)))),regret=float(y.max()-y[picked].mean()),
                hit=float((np.isclose(y,y.max(),rtol=0,atol=1e-10)*picked).sum()/picked.sum()))


def drug(prefix):
    org=ROOT/'lcw_functional_branch30_20261203';sys.path.insert(0,str(org))
    from panel import load
    lines,_,actions,_,_,_,groups,_=load(org)
    each=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for f,pair in enumerate(combinations(range(len(lines)),2)):
        file=np.load(OUT/f'{prefix}{f}.npz'); assert not set(pair)&set(file['train'])
        assert file['ids'].tolist()==list(pair)
        for i,g in enumerate(pair):
            local={k:file[k][i] for k in ['open','skip','common','direct','target_direct']}
            local['swapped']=file['skip'][i]+file['effect'][1-i];np.testing.assert_allclose(file['swapped'][i],local['swapped'])
            if np.isfinite(file['restart'][i]).all():
                for k in ('open','skip','direct','target_direct','common'):local[k+'_matched']=local[k]
                local['restart']=file['restart'][i]
            for tag,p in local.items():
                scored=[scoremenu(y,p[aa]) for gi,_,_,aa,y in groups if gi==g and len(aa)>1]
                for met in scored[0]:each[met][tag][g].append(float(np.mean([a[met] for a in scored])))
    return dict(actions=len(actions),lines=list(lines),n_menus=sum(len(a)>1 for _,_,_,a,_ in groups),
                metrics={k:summarize(v) for k,v in each.items()})


def crc():
    from openpyxl import load_workbook
    path=ROOT/'lcw_midstate150_20261203/external-fork/Supp_Figure_7_Source_Data.xlsx'; doses=defaultdict(lambda:defaultdict(list))
    for s in load_workbook(path,read_only=True,data_only=True):
        for a,v,name,*_ in list(s.values)[4:]:
            k=re.fullmatch(r'QR_(HCTbc|SW6bc)_DT([1-4])_P4_5-Fu',name)
            if k and a>0: doses[k.groups()][a].append(v)
    each=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for (line,number),rows in doses.items():
        i=int(number)-1; A=np.load(OUT/f'crc{line}{i}.npz'); y=np.array([np.mean(rows[a]) for a in sorted(rows)])
        np.testing.assert_allclose(A['y'][i],y); assert i not in A['train']
        group=f'{line}_{number}'; variants={k:[A[k][i]] for k in ('open','direct','skip','common','restart')}
        variants['swapped']=[A['skip'][i]+A['effect'][j] for j in range(4) if j!=i]
        for key,curves in variants.items():
            for curve in curves:
                values=scoremenu(-y,-curve)
                for met,v in values.items():each[met][key][group].append(v)
    return {k:summarize(v) for k,v in each.items()}


if __name__=='__main__':
    raw=np.load(ORIG); out={'rounds':development(raw),'clone':clone(raw),'lung_rna':drug('lung-rna'),'crc':crc()}
    if (OUT/'lung-selected14.npz').exists(): out['lung_selected']=drug('lung-selected')
    (HERE/'summary.json').write_text(json.dumps(out, indent=2,allow_nan=False)+'\n')
    print('VERIFIED', sorted(out), out['rounds']['max_diff'])
