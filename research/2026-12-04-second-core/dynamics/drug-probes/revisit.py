"""Exploratory return to two previously scored drug screens under the locked PDxO decision rule."""
import json
from pathlib import Path
import sys

import numpy as np

import pdxo_decision as module
import run

name=sys.argv[1];d=run.read(name);module.pdxo.load=lambda _:d
folder=Path('retrospective')/name;module.freeze(folder);z=np.load(folder/'pdxo-decision.npz');rows={}
for j,(tr,te) in enumerate(d['folds']):
    h=f'{j}/';test,p,q=[z[h+k] for k in ('test','probes','menu')];fit,dev=run.split_inner(tr,d['ids']);pool,qualified=run.menu(d,fit);assert np.array_equal(q,qualified); t=run.eligible(d,tr,pool,q);f=run.eligible(d,fit,pool,q);v=run.eligible(d,dev,pool,q);sel=[list(pool).index(a) for a in p]; act=np.r_[pool,q]; bv=run.make_base(d,f,v,act);bt=run.make_base(d,t,test,act);y=d['y'];wrong=run.swap_row(d['ids'][test],d['stage'][test]);
    summary={}
    for method in ('assimilated','ridge','svd','joint','kernel'):
        costs=[run.loss(run.readouts(bv,y[f][:,pool],y[v][:,pool],sel,method,l),y[v][:,q]).mean(0) for l in run.LAM];li=min(range(3),key=lambda i:(costs[i][0],costs[i][4]));me=run.readouts(bt,y[t][:,pool],y[test][:,pool],sel,method,run.LAM[li]);assert np.allclose(me,z[h+method]);other=run.readouts(bt,y[t][:,pool],y[test[wrong]][:,pool],sel,method,run.LAM[li]);summary[method]={'own':run.loss(me,y[test][:,q]).mean(0).tolist(),'other':run.loss(other,y[test][:,q]).mean(0).tolist()}
    summary['common']=run.loss(bt['b'][:,12:],y[test][:,q]).mean(0).tolist();rows[str(j)]=summary
Path('revisit-'+name+'.json').write_text(json.dumps(rows,indent=2));print(name,{k:v['own'][0] if isinstance(v,dict) else v[0] for k,v in summary.items()})
