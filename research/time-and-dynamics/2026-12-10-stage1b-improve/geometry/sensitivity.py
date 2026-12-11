"""Read frozen weights; compare geometric orientations at non-degenerate strength."""
import json
import sys
from pathlib import Path
from run import Predictor, Atlas, quant
import numpy as np


def prepare(path, genes):
    with np.load(path) as f:
        a={k:f[k] for k in ('trajectory_id','step_index','split','group_id','source_time_hours','elapsed_hours','background_id')}
        assert (f['source_observed'][:,genes]&f['target_observed'][:,genes]).all()
        z=[v[m] for v,m in zip(f['source_x'][:,:,genes],f['source_valid'])]
        y=np.stack([quant(v[m]) for v,m in zip(f['target_x'][:,:,genes],f['target_valid'])])
    return a,z,y


def evaluate(out, data, external):
    w=np.load(out/'weights.npz')
    score=json.loads((out/'summary.json').read_text())
    sources=[prepare(p,w['genes']) for p in [data,external]]
    results={}; arrays={}
    for label,(a,z,y) in zip(('same','external'),sources):
        for cohort,picked in score['full'].items():
            if label=='external' and cohort!='Cuomo':continue
            use=a['split']=='test'
            if label=='same': use &= a['background_id']==cohort
            pairs=[]
            for trajectory in np.unique(a['trajectory_id'][use]):
                ids=np.flatnonzero(use&(a['trajectory_id']==trajectory));ids=ids[np.argsort(a['step_index'][ids])]
                pairs.extend(zip(ids[:-1],ids[1:]))
            indices=np.array(pairs); groups=a['group_id'][indices[:,0]]
            atlas=Atlas(w[cohort+'_refcells'])
            budgets={'all':[(picked,'all')]}
            if label=='same':
                units=sorted(picked['groups'])
                for n,items in score['curve'][cohort].items():
                    checks=[]
                    for item in items:
                        seed=next(i for i in range(200) if sorted(np.random.default_rng(1100+i).choice(units,int(n),replace=False))==item['groups'])
                        checks.append((item,f'{n}_{seed}'))
                    budgets[n]=checks
            for n,configs in budgets.items():
                for item,tag in configs:
                    key=f'{cohort}_{tag}_{item["alpha"]}_local'
                    r=dict(zip(map(tuple,w[key+'_schedules']),w[key+'_common']))
                    params=w[key+'_mean'],w[key+'_scale'],w[key+'_beta'],r
                    m=Predictor(a,params,atlas,None)
                    for strength,g in (('fixed',.5),('dev',float(item['gain']))):
                        for mode in ('iso','trace','local','global','wrong','random'):
                            op='iso' if mode=='trace' else mode
                            gain=g+(1-g)*8/32 if mode=='trace' else g
                            pred=np.stack([quant(m.step(m.step(z[i],i,op,gain),j,op,gain)) for i,j in pairs])
                            errs=np.sqrt(((pred-y[indices[:,1]])**2).mean(1))
                            by={str(group):float(errs[groups==group].mean()) for group in sorted(set(groups))}
                            name='/'.join((label,cohort,n,tag,strength,mode))
                            arrays[name]=pred
                            results[name]=dict(score=float(np.mean(list(by.values()))),groups=by)
    np.savez_compressed(out/'sensitive_predictions.npz',**arrays)
    reduced={}
    for name,row in results.items():
        study,cohort,n,tag,strength,mode=name.split('/')
        reduced.setdefault('/'.join([study,cohort,n,strength]),{}).setdefault(mode,[]).append(row['score'])
    reduced={k:{m:float(np.mean(v)) for m,v in row.items()} for k,row in reduced.items()}
    (out/'sensitivity.json').write_text(json.dumps({'means':reduced,'per_subset':results},indent=1))
    print(reduced)

if __name__=='__main__':evaluate(Path(sys.argv[1]),*sys.argv[2:])
