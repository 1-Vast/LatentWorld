"""Replay weights; poison held-out endpoints; independently score frozen rankings per source."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

import run


def equal(a,b):
    if a.dtype.kind in 'SU':return np.array_equal(a,b)
    return np.array_equal(a,b,equal_nan=True)


def verify(name):
    read0=run.read;d=read0(name);root=Path('locked');pred=np.load(root/(name+'-forecast.npz'));re=np.load(Path('replay')/(name+'-forecast.npz'))
    assert set(re.files)==set(pred.files) and all(equal(pred[k],re[k]) for k in pred.files)
    tests=0;scored=0;diff=0.;sc=defaultdict(lambda:defaultdict(list));sources=[]
    for fi,(tr,te) in enumerate(d['folds']):
        prefix=f'{fi}/'; pool=pred[prefix+'pool'];menu=pred[prefix+'menu'];selected=pred[prefix+'test'];sw=pred[prefix+'swap_index'];who=d['ids'][selected]
        assert not set(d['ids'][tr])&set(d['ids'][te]);assert not set(pool)&set(menu)
        for j,h in enumerate(sw):
            if h>=0: assert who[j]!=who[h] and d['stage'][selected[j]]==d['stage'][selected[h]]
        dx={k:v.copy() if isinstance(v,np.ndarray) else v for k,v in d.items()};rng=np.random.default_rng(fi+300)
        ix=np.ix_(te,menu);yy=dx['y'][ix];dx['y'][ix]=np.where(np.isfinite(yy),rng.normal(5000,40,yy.shape),np.nan)
        if dx['m'] is not None:
            dx['m'][te]=rng.normal(0,300,dx['m'][te].shape)
            for r in range(dx['rep'].shape[2]):dx['rep'][te[:,None],menu[None,:],r]=rng.normal(0,300,yy.shape)
        dx['folds']=[(tr,te)];run.read=lambda k:dx;dest=Path('poison')/(name+str(fi));run.fit(name,dest);run.read=read0
        poison=np.load(dest/(name+'-forecast.npz'))
        for k in poison.files:
            assert equal(pred[prefix+k.split('/',1)[1]],poison[k]),(name,k);tests+=1
        reps=1 if d['rep'] is None else 3
        for r in range(reps):
            yy=d['y'][selected][:,menu] if reps==1 else (d['rep'][selected][:,menu,(r+1)%3]+d['rep'][selected][:,menu,(r+2)%3])/2
            for budget in (2,4):
                for method in ('assimilated','ridge','kernel','joint','svd','analog'):
                    label=f'cost-{budget}-{method}';pr=pred[prefix+label+'-'+str(r)]
                    for u,truth,pp in zip(who,yy,pr):
                        js=[j for j in range(len(menu)) if np.isfinite(truth[j])];order=sorted(js,key=lambda j:(-pp[j],j));best=max(truth[js]);reg1=best-truth[order[0]];reg3=best-max(truth[order[:3]])
                        sc[label][u].append([reg1,reg3,reg1<=1e-10,reg3<=1e-10]);scored+=4
        sources.append({'test_rows':len(selected),'unique_sources':len(set(who)),'probe_and_candidate_overlap':len(set(pool)&set(menu))})
    stats=json.loads(Path(name+'-results.json').read_text());
    for lab,groups in sc.items():
        for u,values in groups.items():
            diff=max(diff,float(np.max(abs(np.mean(values,axis=0)-np.array(stats['future_sources_by_unit'][lab][u][:4])))))
    assert diff<1e-11,(name,diff)
    return dict(replay_arrays=len(re.files),forecast_and_index_arrays_identical_after_test_poison=tests,decision_metrics_recomputed=scored,max_abs_scoring_difference=diff,folds=sources)


if __name__=='__main__':
    out={s:verify(s) for s in ('aml','gdsc','chla')};Path('verification.json').write_text(json.dumps(out,indent=2));print(out)
