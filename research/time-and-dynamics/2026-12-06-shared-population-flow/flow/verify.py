"""Independent NumPy score replay, preserving the recipient origin when exchanging displacements."""
import json
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

import run


def match(a,b):
    return linear_sum_assignment(cdist(a,b,'sqeuclidean'))[1]


def score(y,target,dirs,g):
    p=np.sort(y@dirs,axis=1);q=np.sort(target@dirs,axis=1)
    e=np.sqrt(np.square(p-q).mean((1,2)))
    m=np.sqrt(np.square(y.mean(1)-target.mean(1)).mean(1))
    return np.mean([[e[g==i].mean(),m[g==i].mean()] for i in np.unique(g)],0)


@torch.no_grad()
def study(folder):
    results=json.loads((folder/'test.json').read_text()); dev=json.loads((folder/'development.json').read_text())
    a=np.load(folder/'targets.npz'); g=a['groups'][a['split']=='test']; t=a['t'][a['split']=='test']; x=a['clouds'][a['split']=='test']; dirs=a['eval_dirs']; worst=0.; count=0
    swap_valid=np.array([sum((t==s).all(1))>1 for s in t]); out={}
    for file in folder.glob('*-test.npz'):
        r=int(file.name[1:3]); config=run.ROUNDS[r-1];pred=np.load(file)
        for key in pred.files:
            valid=swap_valid if key=='swap' else np.ones(len(g),bool)
            actual=score(pred[key][valid],x[valid,2],dirs,g[valid]); expected=results['scores'][config[0]][key]['mean']
            worst=max(worst,float(abs(actual-expected).max()));count+=2
    for family in ('state','noise'):
        r=dev['chosen'][family];_,origin,_,_,moments,_,steps=run.ROUNDS[r-1]
        model=run.Field();model.load_state_dict(torch.load(folder/f'R{r:02d}.pt',map_location='cpu',weights_only=True));model.eval(); start=run.tensor(x[:,0]); a,b,_=run.schedules(run.tensor(t));noise=run.tensor(np.random.default_rng(602).normal(size=(1,run.N,run.D)))
        mid=run.advance(model,start,a,origin,moments,steps,noise).numpy(); init=x[:,0];alt=mid.copy()
        for schedule in np.unique(t,axis=0):
            ids=np.flatnonzero((t==schedule).all(1))
            for i,j in zip(ids,np.roll(ids,1)):
                # Optimal transport supplies a matching convention for destructive measurements.
                donor_delta=mid[j][match(init[j],mid[j])]-init[j]
                alt[i]=init[i]+donor_delta[match(init[i],init[j])]
        own=run.advance(model,run.tensor(mid),b,origin,moments,steps,noise).numpy();changed=run.advance(model,run.tensor(alt),b,origin,moments,steps,noise).numpy()
        v=swap_valid
        out[family]={'n':int(sum(v)),'own':score(own[v],x[v,2],dirs,g[v]).tolist(),'swapped_displacement':score(changed[v],x[v,2],dirs,g[v]).tolist()}
    return {'numpy_score_replay':{'checked':count,'maximum_absolute_error':worst},'transport_matching_control':out}

if __name__=='__main__':
    torch.set_num_threads(2); run.DEVICE=torch.device('cpu');print(json.dumps({k:study(Path('out')/k) for k in ('Cuomo','Jerber')},indent=2))
