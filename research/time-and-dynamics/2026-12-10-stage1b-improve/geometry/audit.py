"""Re-score all archived primary predictions on independent indexed RNA and compare training limits."""
from pathlib import Path
import sys,json
import numpy as np

root,path=Path(sys.argv[1]),sys.argv[2]
with np.load(root/'predictions.npz') as q,np.load(path) as f:
    genes,levels=q['genes'],q['levels']
    y=np.stack([np.quantile(x[m][:,genes],levels,axis=0).T.ravel() for x,m in zip(f['target_x'],f['target_valid'])])
    labs=f['group_id']; role=f['split']; errors=[]; ident=[]
    summary=json.loads((root/'summary.json').read_text())
    count=0
    for study,row in summary['full'].items():
        own=sorted(row['groups'])
        cases=[('all',row)]+[(f'{k}_{next(z for z in range(200) if sorted(np.random.default_rng(1100+z).choice(own,int(k),replace=False))==v["groups"])}',v) for k,items in summary['curve'][study].items() for v in items]
        for tag,v in cases:
            for key,expected in v['scores'].items():
                split,mode=key.split('/');name=f'{study}_{tag}_{split}'
                pairs=q[name+'_pairs'];p=q[name+'_'+mode]
                assert (role[pairs]==split).all()
                assert not set(labs[pairs.ravel()])&set(v['groups'])
                rmse=np.sqrt(((y[pairs[:,1]]-p)**2).mean(1))
                macro=np.mean([rmse[labs[pairs[:,0]]==g].mean() for g in set(labs[pairs[:,0]])])
                errors.append(float(abs(macro-expected['score'])));count+=1
            if v['geometry_mix']==0:
                for sp in ('val','test'):
                    n=f'{study}_{tag}_{sp}'
                    ident.append(float(np.max(np.abs(q[n+'_iso']-q[n+'_gated']))))
    report=dict(score_count=count,max_error=max(errors),zero_gate_recoveries=len(ident),max_gate_deviation=max(ident))
    assert max(errors)<1e-9 and max(ident)<1e-9
    (root/'audit.json').write_text(json.dumps(report,indent=2))
    print(report)
