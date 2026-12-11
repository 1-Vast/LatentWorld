"""Independent raw-menu scorer, source-level splits and synthetic readout control."""
from pathlib import Path
from collections import defaultdict
import json,copy
import numpy as np
from functional import inputs,splits,SPECS
from run_readout import panels,OLD
from direction import dump,sha
def macro(z,p,ids,stage):
    rows=defaultdict(lambda:defaultdict(list))
    for key,t,a,b in zip(ids,stage,z,p):
        wins=np.flatnonzero(abs(b-max(b))<=1e-10);rows[str(key)][str(t)].append(max(a)-sum(a[w] for w in wins)/len(wins))
    return float(np.mean([np.mean([np.mean(v) for v in inner.values()]) for inner in rows.values()]))
def planted(d):
    sums=defaultdict(list);gen=[]
    for tr,pairs in splits(d,np.arange(len(d.ids))):
        # Define a one-dimensional true readout in the train RNA feature space with no real drug labels.
        cols=np.argsort(-(d.mid[tr].var(0)+(d.mid[tr]-d.start[tr]).var(0)),kind='stable')[:128]
        x=d.mid[:,cols].copy();tref={t:x[tr[d.stage[tr]==t]].mean(0) for t in set(d.stage[tr])}
        x-=np.stack([tref.get(t,x[tr].mean(0)) for t in d.stage]);den=np.maximum(np.vstack([d.mid[tr][:,cols],d.start[tr][:,cols]]).std(0),.2);x/=den
        ax=np.linalg.svd(x[tr],full_matrices=False)[2][0];sc=x@ax
        ident=copy.copy(d);ident.y=np.stack([sc,-sc],axis=1);i,j=pairs.T
        bp,xx=inputs(ident,tr,pairs);k=SPECS.index((0,0,0));own,wrong=np.split(xx[k],2)
        held=abs(sc[i])>1e-6
        for n,mat in [('own',bp+own),('swapped',bp+wrong)]:
            sums[n].extend((mat.argmax(1)[held]==ident.y[i].argmax(1)[held]).tolist())
        gen.extend(list(zip(i.tolist(),j.tolist())))
    return dict(rows=len(gen),own_correct=int(sum(sums['own'])),swapped_correct=int(sum(sums['swapped'])),chance=.5,
                target='synthetic +/- training RNA PC1 score, ridge fixed, no observed drug labels')
def main():
    diff=0;nc=0;checks={};arrays=0;logs=0;rows=0
    for label in ['CHLA9','PDO','PDOsingle','PDOreverse','Dalin']:
        d,rep,meta=panels(label);q=np.load('out/'+label+'.npz');res=json.load(open(label+'_results.json'));design=json.load(open('out/'+label+'_design.json'))
        i=q['i'];rows+=len(i)
        for name,score in res['scores'].items():
            err=abs(macro(q['y'],q[name],d.ids[i],d.stage[i])-score);diff=max(diff,err);nc+=len(i)
        cross=0;counts=defaultdict(list)
        for k,fold in enumerate(design):
            t=np.array(fold['train']);p=np.array(fold['pairs']);assert not set(d.ids[t]) & set(d.ids[p.flatten()])
            actual=q['common'][q['fold']==k];expect=np.stack([d.y[t[d.stage[t]==d.stage[h]]].mean(0) for h in p[:,0]])
            cross=max(cross,np.max(abs(actual-expect)))
        for c in res['cases']:
            ix=[np.flatnonzero((q['fold']==c['fold']) & (i==idx))[0] for idx in [c['i'],c['j']]]
            a,b=c['a'],c['b']
            for n in res['scores']:
                u,v=q[n][ix];counts[n].append(min(u[a]-u[b],v[b]-v[a])>1e-10)
        assert all(sum(v)==res['flip'][n]['strict'] for n,v in counts.items()) and cross<1e-10
        assert len(list(Path('out').glob(label+'_*_weights.pkl')))==len(design)
        checks[label]=dict(menus=len(i),frozen_b_max_error=float(cross))
        arrays+=len(q.files)
    traces=json.load(open('CHLA9_trace.json'));glob=json.load(open('locked.json'))
    for trace in [p['steps'] for p in traces]+[glob['trace']]:
        assert len(trace)==100 and all(a[3]<=a[2]+1e-12 for a in trace) and all(abs(v[3]-w[2])<1e-12 for v,w in zip(trace,trace[1:]))
        logs+=len(trace)
    d,_,_=panels('CHLA9');source=Path('raw')
    manifest={str(p):{'sha256':sha(p),'bytes':p.stat().st_size} for p in [*sorted(source.glob('*')),OLD/'raw/chla.pkl',OLD/'raw/GSE166425_countTable.csv.gz',*sorted(Path('.').glob('*.py')), *[OLD/n for n in ['direction.py','panels.py','test_measured.py']],Path('PROTOCOL.md')] if p.is_file()}
    dump('source_manifest.json',manifest);assert diff<1e-12
    files=[*sorted(Path('out').glob('*.npz')),*sorted(Path('out').glob('*weights.pkl'))]
    dump('validation.json',dict(score_values=nc,rows=rows,arrays=arrays,max_score_err=float(diff),panels=checks,round_entries=logs,
                    archived_files=len(files),archived_bytes=sum(p.stat().st_size for p in files),planted=planted(d)))
if __name__=='__main__':main()

