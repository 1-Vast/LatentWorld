"""Same-input, two-channel direct baselines and physical-well sensitivity."""
from collections import Counter
from importlib.util import module_from_spec,spec_from_file_location
from itertools import product
import json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist

import probe

spec=spec_from_file_location('probe_local_audit',Path(__file__).with_name('audit.py'))
aud=module_from_spec(spec)
spec.loader.exec_module(aud)
METHODS=['equivalent_direct','local_linear','carry','ridge','kernel_ridge','learned_shrinkage']
ALPHAS=[.01,.1,1.,10.,100.]


def prep(data):
    raw={k:aud.source(k) for k in probe.CALIBRATION}
    out=[]
    for rr in data:
        if rr['kind']!='ratio':continue
        line,layout,dose=rr['source']
        j=(8 if layout=='14+14' else 20)+dose-1
        m=int(4*rr['target'][-1])-1
        ns,nr,_,valid,p0,_=raw[line]
        arms=[]
        hold=[]
        for k in [j,j+3]:
            v=valid[k,1,:,0]&valid[k,1,:,-1]
            arms.append(np.array([[ns[k,1,v,t].mean(),nr[k,1,v,t].mean()] for t in [0,-1]]))
            arm_probe=[]
            for omit in np.where(v)[0]:
                w=v.copy();w[omit]=False
                arm_probe.append(np.array([ns[k,1,w,-1].sum()/ns[k,1,w,0].sum(),nr[k,1,w,-1].sum()/nr[k,1,w,0].sum()]))
            v=valid[k,m,:,0]&valid[k,m,:,-1]
            arm_truth=[]
            for omit in np.where(v)[0]:
                w=v.copy();w[omit]=False
                arm_truth.append(np.log((ns[k,m,w,-1]+nr[k,m,w,-1]).sum()/(ns[k,m,w,0]+nr[k,m,w,0]).sum()))
            hold.append((arm_probe,arm_truth))
        z=np.array(arms)
        g=z[:,1,:]/z[:,0,:]
        p=p0[m]
        carried=rr['pred']['carry']
        direct=np.log1p(p@(g[0]-g[1])/(p@g[1]))
        assert abs(direct-rr['pred']['subgroup'])<1e-12
        ref=z[:,0,1].sum()/z[:,0].sum()
        d=np.log(g[0]/g[1])
        local=carried+(p[1]-ref)*(d[1]-d[0])
        feat=np.r_[np.log(z).ravel(),np.log(g).ravel(),p[1],ref,(p[1]-ref)*d,
                   carried,d,local,dose/3.,int(layout=='weekly'),int(line.startswith('MCF7')),
                   int('Pacli' in line),direct]
        preds=[np.log(p@a/(p@b)) for a,b in product(hold[0][0],hold[1][0])]
        labels=[a-b for a,b in product(hold[0][1],hold[1][1])]
        out.append(dict(key=(line,layout,dose),mix=rr['target'][-1],x=feat,y=rr['observed'],
                   separated=rr['separated'],carry=float(carried),equivalent_direct=float(direct),local_linear=float(local),
                   hold_correct=sum(v*yy>0 for v,yy in product(preds,labels)),hold_total=len(preds)*len(labels),
                   probe_omit_correct=sum(v*rr['observed']>0 for v in preds),probe_omit_total=len(preds)))
    return out


def predict(tr,te,method,alpha=1.):
    if method in METHODS[:3]:return np.array([r[method] for r in te])
    if method=='learned_shrinkage':
        dz=np.array([r['equivalent_direct']-r['carry'] for r in tr])
        y=np.array([r['y']-r['carry'] for r in tr])
        weight=np.clip((dz@y)/(dz@dz),0,1) if dz@dz>1e-14 else 1.
        return np.array([r['carry']+weight*(r['equivalent_direct']-r['carry']) for r in te])
    x=np.stack([r['x'] for r in tr])
    mu=x.mean(0);sd=np.maximum(x.std(0),.1)
    xx=(x-mu)/sd;tt=(np.stack([r['x'] for r in te])-mu)/sd
    if method=='kernel_ridge':
        norm=max(1,np.count_nonzero(x.std(0)>1e-12))
        q=np.exp(-cdist(xx,xx,'sqeuclidean')/(2*norm))
        g=np.exp(-cdist(tt,xx,'sqeuclidean')/(2*norm))
    else:
        q=xx@xx.T
        g=tt@xx.T
    y=np.array([r['y'] for r in tr]);mean=y.mean()
    return mean+g@np.linalg.solve(q+np.eye(len(tr))*alpha,y-mean)


def metric(y,d):
    correct=.5+.5*np.sign(y)*np.sign(d)
    return dict(regret=float(np.mean(abs(y)*(1-correct))),rmse=float(np.mean((d-y)**2)**.5),
                correct=float(correct.sum()),n=len(y))


def outer(train,test):
    keys=sorted({r['key'] for r in train})
    scores={}; selected_alpha={}; out={}
    for m in METHODS:
        aa=ALPHAS if m in ['ridge','kernel_ridge'] and len(keys)>1 else [1.]
        best=None
        for a in aa:
            y=[];d=[]
            for key in keys:
                tri=[r for r in train if r['key']!=key]
                te=[r for r in train if r['key']==key]
                if not tri:continue
                d.extend(predict(tri,te,m,a));y.extend([r['y'] for r in te])
            scr=metric(np.array(y),np.array(d)) if y else dict(regret=0.,rmse=0.)
            if best is None or scr['rmse']<best['rmse']-1e-12:
                best=scr;selected_alpha[m]=a
        scores[m]=best
        out[m]=predict(train,test,m,selected_alpha[m])
    winner=min(METHODS,key=lambda m:(round(scores[m]['regret'],10),round(scores[m]['rmse'],10),METHODS.index(m)))
    out['selected_direct']=out[winner]
    return out,winner


def main():
    rows=prep(json.loads(Path('predictions.json').read_text()))
    results={};details={}
    for mode in ['other_doses','other_systems','other_parents']:
        records=[]
        for key in sorted({r['key'] for r in rows}):
            name,_,dose=key
            if mode=='other_doses': train=[r for r in rows if r['key'][0]==name and r['key'][2]!=dose]
            elif mode=='other_systems':train=[r for r in rows if r['key'][0]!=name]
            else:train=[r for r in rows if r['key'][0].split('_')[0]!=name.split('_')[0]]
            te=[r for r in rows if r['key']==key]
            out,winner=outer(train,te)
            for j,r in enumerate(te):
                preds={m:float(d[j]) for m,d in out.items()}
                records.append(dict(source=key,mix=r['mix'],y=r['y'],pred=preds,selected=winner,ntrain=len(train)))
        summary={}
        for name in ['all',*probe.CALIBRATION]:
            subset=[r for r in records if name=='all' or name==r['source'][0]]
            y=np.array([r['y'] for r in subset])
            summary[name]={m:metric(y,np.array([r['pred'][m] for r in subset])) for m in subset[0]['pred']}
            summary[name]['selected_counts']=dict(Counter(r['selected'] for r in subset))
        results[mode]=summary;details[mode]=records
    diagnostics={}
    for name in ['all',*probe.CALIBRATION]:
        z=[r for r in rows if name=='all' or r['key'][0]==name]
        by={}
        for r in z:by.setdefault(r['key'],[]).append(r)
        opp=[v for v in by.values() if len(v)==2 and v[0]['y']*v[1]['y']<0]
        diagnostics[name]=dict(n=len(z),corrected=sum(r['carry']*r['y']<0 and r['equivalent_direct']*r['y']>0 for r in z),
             harmed=sum(r['carry']*r['y']>0 and r['equivalent_direct']*r['y']<0 for r in z),
             within_5pct_arms=sum(abs(r['y'])<np.log(1.05) for r in z),
             within_10pct_arms=sum(abs(r['y'])<np.log(1.10) for r in z),
             opposite_pairs_touching_5pct=sum(any(abs(r['y'])<np.log(1.05) for r in pair) for pair in opp),
             opposite_pairs_touching_10pct=sum(any(abs(r['y'])<np.log(1.10) for r in pair) for pair in opp),
             leave_one_probe_and_test_correct=int(sum(r['hold_correct'] for r in z)),
             leave_one_probe_and_test_total=sum(r['hold_total'] for r in z),
             correct_every_leave_one_probe_and_test=sum(r['hold_correct']==r['hold_total'] for r in z),
             leave_one_probe_correct=int(sum(r['probe_omit_correct'] for r in z)),
             leave_one_probe_total=sum(r['probe_omit_total'] for r in z))
    Path('direct-details.json').write_text(json.dumps(details,allow_nan=False))
    Path('direct-scores.json').write_text(json.dumps(dict(results=results,diagnostics=diagnostics),indent=2,
                                                     default=lambda v:v.item(),allow_nan=False))


if __name__=='__main__':
    main()
