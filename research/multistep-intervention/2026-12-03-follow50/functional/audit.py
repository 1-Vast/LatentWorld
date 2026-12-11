from collections import defaultdict
from pathlib import Path
import hashlib,json,itertools,sys,statistics
import numpy as np
from run import ROOT,D,OUTER,predict
from model import measure,evaluate
from study import dump,OLD
sys.path.insert(0,str(OLD/'deps'))
import openpyxl
def meanby(rows,key):
    v=defaultdict(list)
    for r in rows:
        if key in r['scores']:v[r['g']].append(r['scores'][key])
    out={k:np.mean(q,0) for k,q in v.items()}
    return np.mean(list(out.values()),0).tolist(),{str(k):v.tolist() for k,v in out.items()}
def source_grid():
    ls=D.names.tolist()
    choose={tuple(a):i for i,a in enumerate(json.load(open(OLD/'results/splits.json'))['actions'])}
    sh=openpyxl.load_workbook(OLD/'raw/dtp2.xlsx',read_only=True,data_only=True).active.values
    next(sh);next(sh);blocks=defaultdict(lambda:defaultdict(list))
    for line,a,dose,target,cond,c,y,c2,*_ in sh:
        if line not in ls or str(cond).lower()!='sequential' or (a,dose) not in choose or c is None or c<=0:continue
        blocks[ls.index(line),c,c2][choose[a,dose]].append((c-y)/c)
    group=defaultdict(list)
    for (g,*_),d in sorted(blocks.items()):
        if len(d)<2:continue
        acts=sorted(d);group[g].append((acts,np.array([statistics.median(d[a]) for a in acts])))
    return group
def independent(y,p):
    y=list(y);p=list(p);best={i for i,v in enumerate(y) if max(y)-v<=1e-10}
    pick={i for i,v in enumerate(p) if max(p)-v<=1e-9}
    errs=[];pair=[]
    for i,j in itertools.combinations(range(len(y)),2):
        gap=y[i]-y[j];dg=p[i]-p[j];errs.append((gap-dg)**2)
        if abs(gap)>1e-10:pair.append(.5 if abs(dg)<=1e-9 else float(gap*dg>0))
    return np.array([len(best&pick)/len(pick),max(y)-statistics.mean(y[i] for i in pick),statistics.mean(pair) if pair else .5,np.sqrt(statistics.mean(errs))])
def rect(rows):
    v=defaultdict(list);dots=defaultdict(list)
    for r in rows:
        b=np.array(r['pred']['old_common']);s=np.array(r['pred']['open']);y=np.array(r['y'])
        h0=r['scores']['old_common'][0];h=r['scores']['open'][0]
        v[r['g']].append([float(not np.array_equal(abs(s-s.max())<1e-9,abs(b-b.max())<1e-9)),max(h-h0,0),max(h0-h,0)])
        i,j=np.triu_indices(len(b),1)
        actual=(y-b)[i]-(y-b)[j];forecast=(s-b)[i]-(s-b)[j]
        dots[r['g']].append([np.mean(actual**2),np.mean(forecast**2),np.mean(actual*forecast)])
    vv=np.mean([np.mean(z,0) for z in v.values()],0);a,f,af=np.mean([np.mean(z,0) for z in dots.values()],0)
    return dict(changed=vv[0],corrected=vv[1],harmed=vv[2],residual_cosine=af/np.sqrt(a*f),residual_amp_ratio=np.sqrt(f/a))
def main():
    rows=json.loads((ROOT/'test/groups.json').read_text());folds=json.loads((ROOT/'lock.json').read_text())
    source=source_grid();diff=[];n=0
    for r in rows:
        a,y=source[r['g']][r['block']]
        assert a==r['action'];diff.append(max(abs(y-r['y'])))
        for k,p in r['pred'].items():
            diff.append(max(abs(independent(y,p)-r['scores'][k])));n+=1
    assert max(diff)<1e-10
    mainrows=[r for r in rows if r['g']<6];ext=[r for r in rows if r['g']==6]
    met={}; lines={}
    for tag,rr in [('six',mainrows),('seven',ext),('four',[r for r in mainrows if r['g'] in [0,2,4,5]])]:
        met[tag]={};lines[tag]={}
        for k in sorted({k for r in rr for k in r['scores']}):
            met[tag][k],lines[tag][k]=meanby(rr,k)
    synth={};errors=[];oracle=[];first=[]
    for name,tr,he in OUTER:
        c=folds[name]['open']['config'];arr=np.load(ROOT/'test'/(name+'.npz'))
        x=predict(D,tr,c)[0];errors.append(np.max(abs(x[list(he)]-arr['open'])))
        before=(D.seq.copy(),D.aux.copy(),D.p.copy(),D.m.copy(),D.blocks)
        D.seq[list(he)]=np.nan;D.aux[:,list(he)]=np.nan;D.p[list(he)]=np.nan;D.m[list(he)]=np.nan
        D.blocks=[[] if g in he else b for g,b in enumerate(D.blocks)]
        q=predict(D,tr,c)[0];errors.append(np.max(abs(q[list(he)]-arr['open'])))
        D.seq,D.aux,D.p,D.m,D.blocks=before
        known=np.array([g for g in tr if np.isfinite(D.m[g,0])])
        for g in he:
            if not np.isfinite(D.m[g,0]):continue
            weight=np.load(ROOT/'test'/(name+'-weights.npz'));ix=weight['open_ix'];origin=weight['open_source'][g]
            skipped=origin+weight['open_firstmu'];predm=weight['open_mid'][g];real=D.m[g,ix]
            first.append(dict(g=g,rmse=[np.mean((t-real)**2)**.5 for t in (origin,skipped,predm)]))
            pp,_=predict(D,tr,c,override='restart')
            po,_=predict(D,known,{**c,'teacher':1.},override='restart')
            pc=np.tile(D.seq[known].mean(0),(len(D.x),1));ph,_=predict(D,known,{**c,'teacher':1.})
            oracle.append(dict(g=g,scores={k:evaluate(D,p,g).tolist() for k,p in [('measured_common',pc),('measured_trained_measured',po),('measured_trained_predicted',ph),('all_trained_measured',pp)]}))
    assert max(errors)<1e-10
    old=json.load(open(OLD/'results/scores_full.json')); hist=defaultdict(lambda:defaultdict(list))
    for r in old:
        if r['panel']!='primary' or r['group']=='pooled':continue
        for k,q in r['scores'].items():hist[k][r['line']].append([q['hit'],q['regret']])
    oldv={k:np.mean([np.mean(z,0) for z in d.values()],0).tolist() for k,d in hist.items()}
    archive=json.load(open(OLD/'results/summary.json'))['primary_matched']['means']
    assert all(abs(archive[k]['hit']-v[0])<1e-12 and abs(archive[k]['regret']-v[1])<1e-12 for k,v in oldv.items())
    dump('summary.json',dict(metrics=met,per_line=lines,decisions={t:rect(rr) for t,rr in [('six',mainrows),('seven',ext)]},
                             oracle={k:meanby(oracle,k)[0] for k in oracle[0]['scores']},
                             first_rna=np.mean([np.mean([r['rmse'] for r in first if r['g']==g],0) for g in [0,2,4,5]],0).tolist(),
                             previous_30=oldv,independent_metric_max=float(max(diff)),score_sets=n,reload_poison_max=float(max(errors)),
                             min_changes={k:min(v[k]['count'] for v in folds.values()) for k in ('open','direct')},
                             folds_accepted={n:[j['round'] for j in v['open']['trace'] if j['accepted']] for n,v in folds.items()},
                             external_group_sizes=[len(b['a']) for b in D.blocks[6]],
                             seventh_complete_genes=int(np.isfinite(D.x[6]).sum())))
    print('verified',n,max(diff),max(errors))
if __name__=='__main__':main()
