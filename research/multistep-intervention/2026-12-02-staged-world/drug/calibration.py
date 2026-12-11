"""Cross-number, two-scalar calibration on the three measured transitions."""
from collections import defaultdict
import json
import numpy as np
import torch
from endpoints import model_for
from run import (HERE, SEED, Transition, actions, digest, linear_features, macro,
                 rmse, selected_ridge, tensor, z)

def pieces(model,x,a):
    with torch.no_grad():
        xx,aa=tensor(x),tensor(a)
        return np.stack((model.state(xx).numpy(),
                         model.action(torch.cat((xx,aa),dim=1)).numpy()),axis=-1)

def gains(model,x,a,y):
    design=pieces(model,x,a).reshape(-1,2).astype(float)
    residual=(y-x).reshape(-1).astype(float)
    return np.linalg.solve(design.T@design+.1*np.eye(2),design.T@residual+.1*np.ones(2))

def step(model,x,a,theta):
    return x+pieces(model,x,a)@theta

def calibration(d):
    geo=z(d['geo'])
    first=actions(d['geo_fp'][:1],[2000],[72])
    w=actions(np.zeros((1,128)),[0],[72])
    o=actions(d['geo_fp'][1:],[10000],[72])
    aa=np.vstack((first,w,o))
    allpred=defaultdict(lambda:np.empty((5,2,2,64),dtype=float))
    parameters=[]
    for fold in range(5):
        torch.manual_seed(SEED)
        models={'random':Transition(64,387).eval(),'scratch':model_for(fold,'scratch'),'transfer':model_for(fold,'transfer')}
        for test in range(2):
            train=1-test
            truth=geo[train,1:]
            ctrl=geo[test,:1]
            measured=geo[test,1:2]
            for n,model in models.items():
                shared=gains(model,geo[train,[0,1,1]],aa,truth)
                direct=gains(model,geo[train,[0,0,0]],aa,truth)
                parameters.append(dict(fold=fold,model=n,train_number=train+1,test_number=test+1,
                                       shared=shared.tolist(),direct=direct.tolist()))
                intermediate=z(step(model,ctrl,first,shared))
                for mode,x,t in [('direct',ctrl,direct),('open',intermediate,shared),('restart',measured,shared)]:
                    allpred[n+'_'+mode][fold,test]=np.vstack([step(model,x,a,t) for a in [w,o]])
            allpred['other_measured_total_displacement'][fold,test]=ctrl+(geo[train,2:]-geo[train,0])
    scores={}
    for n,v in allpred.items():
        err=rmse(v,geo[None,:,2:])
        contrast=rmse(v[:,:,1]-v[:,:,0],geo[None,:,3]-geo[None,:,2])
        scores[n]=dict(withdraw=float(err[:,:,0].mean()),sequential=float(err[:,:,1].mean()),
                       branch_difference=float(contrast.mean()),by_number=err.mean(0).tolist())
    np.savez_compressed(HERE/'sequence-calibrated.npz',y=geo[:,2:],**dict(allpred))
    return dict(scores=scores,parameters=parameters)

def direct_chronology(d):
    old=np.load(HERE/'chronology.npz')
    pairs=old['pairs'];fold=old['fold'];key=old['keys'];y=old['y']
    groups=defaultdict(list)
    for i,(row,k) in enumerate(zip(d['labels'],d['drug'])):
        if row[0]=='A549' and float(row[3])==24:
            groups[k,row[1],float(row[5])].append(i)
    refs=[groups[k,r,float(dose)] for k,r,dose in pairs]
    x=z(np.stack([np.average(d['source'][rows],axis=0,weights=d['count'][rows]) for rows in refs]))
    lookup=dict(zip(d['chemicals'],d['fp']))
    a=actions(np.stack([lookup[k] for k in key]),pairs[:,2].astype(float),np.full(len(key),72.))
    X=linear_features(x,a)
    pred=np.empty_like(y)
    alpha=[]
    for h in range(5):
        te,va=fold==h,fold==(h+1)%5
        model,v=selected_ridge(X,y,x,~(te|va),va,key)
        alpha.append(v)
        pred[te]=x[te]+model.predict(X[te])
    np.savez_compressed(HERE/'chronology-direct.npz',pred=pred)
    return dict(alphas=alpha,macro_rmse=macro(pred,y,key))

def main():
    d=np.load(HERE/'panel.npz')
    result=dict(sequence=calibration(d),chronology_direct=direct_chronology(d),
                protocol_sha256=digest(HERE/'sequence-calibration-protocol.md'))
    (HERE/'calibration.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf8')

if __name__=='__main__':
    main()
