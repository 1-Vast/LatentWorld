"""Post-hoc hypothesis, training-only calibration crossed by patients; seal scales first."""
from itertools import combinations
import json
import numpy as np
import torch
from run import ROOT, DATA, ACTIONS, SEEDS, D, fit_predict
from summarize import scores

METHODS=('mlp','lowrank','native','ridge')
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def interaction(y):
    b=torch.stack([y[:,i]-y[:,j] for i,j in combinations(range(4),2)],1)
    return torch.stack((b[0]-b[1],b[2]-b[3])).double()


def scale(pred,true):
    p,t=torch.cat(pred),torch.cat(true)
    return float(((p*t).sum()/p.square().sum().clamp_min(1e-20)).clamp(0,1))


def main():
    d=np.load(DATA)
    names=np.unique(d['donor'])
    cohort=np.array([int(s.startswith('C')) for s in names])
    folds=(np.array([int(s[1:]) for s in names])-1)%3
    def table(a):
        return np.stack([d['x'][(d['donor']==n)&(d['action']==a)][0] for n in names])
    source=table('No Tx')
    y=np.stack([table(a) for a in ACTIONS],1)
    alphas={}
    wdir=ROOT/'inner_weights'
    wdir.mkdir(exist_ok=True)
    for f in range(3):
        available=[list(np.flatnonzero((folds!=f)&(cohort==c))) for c in (1,0)]
        parts=[np.array(sorted(g for group in available for g in group[2*h:2*h+2])) for h in (0,1)]
        for seed in SEEDS:
            for m in METHODS:
                tape=[]
                actual=[]
                for h in (0,1):
                    train, val=parts[h],parts[1-h]
                    assert sorted(cohort[train].tolist())==[0,0,1,1]
                    panel=np.argsort(-source[train[[0,2]]].mean(0),kind='stable')[:D]
                    x=torch.tensor(source[:,panel].copy())
                    y1=torch.tensor(y[:,:,panel].copy())
                    c=x[train].mean(0)
                    xx=(x-c)/(x[train]-c).square().mean().sqrt().clamp_min(.1)
                    pred,*_=fit_predict(xx[train],(y1-x[:,None])[train],torch.ones(4,4,dtype=torch.bool),
                        xx[val],torch.tensor(cohort[train]),cohort[val],m,seed,wdir/f'f{f}_{h}_{m}_{seed}.pt')
                    tape.append(interaction(pred.detach()))
                    actual.append(interaction(y1[val]))
                alphas[f'{f}_{seed}_{m}']=scale(tape,actual)
    (ROOT/'calibration_scales.json').write_text(json.dumps(alphas,indent=2))
    out={}
    with np.load(ROOT/'predictions.npz') as data:
        for m in METHODS:
            record={k:[] for k in ('own','oracle','oracle_alpha','alpha')}
            for f in range(3):
                key=f'f{f}_n8_a4'
                yt=torch.tensor(data[key+'_truth'])
                split={k:[] for k in record}
                for seed in SEEDS:
                    pred=torch.tensor(data[f'{key}_{m}_{seed}'])
                    common=torch.tensor(data[f'{key}_common_{seed}'])
                    coeff=alphas[f'{f}_{seed}_{m}']
                    oracle=scale([interaction(pred-common)],[interaction(yt)])
                    for label,a in [('own',coeff),('oracle',oracle)]:
                        calibrated=common+a*(pred-common)
                        split[label].append(scores(calibrated.numpy(),yt.numpy())['heterogeneity'])
                    split['oracle_alpha'].append(oracle)
                    split['alpha'].append(coeff)
                for k,v in split.items():
                    record[k].extend(np.atleast_1d(np.mean(v,axis=0)).tolist())
            out[m]=dict(records=record,means={k:float(np.mean(v)) for k,v in record.items()})
    (ROOT/'calibration.json').write_text(json.dumps(out,indent=2))
    print({m:v['means'] for m,v in out.items()})

if __name__=='__main__':
    main()
