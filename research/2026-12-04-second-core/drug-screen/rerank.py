"""On a fixed shortlist, re-rank by a state-dependent contrast against the direct winner."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

HIST=Path('/root/autodl-tmp/lcw_second_action.W5L2yXz4/panels')
CONFIGS=[(kind,lam) for kind in ('linear','rbf') for lam in (.1,1.,4.)]
GAINS=[.25,1.,4.]
def load(name):
    f=HIST/(name+'.npz') if name in ('CHLA','A673') else Path(name+'.npz')
    return dict(np.load(f,allow_pickle=False))
def stage(z,s,tr,t):
    return np.stack([z[tr[s[tr]==j]].mean(0) if np.any(s[tr]==j) else z[tr].mean(0) for j in t])
def norm(z):return z-z.mean(1,keepdims=True)
def ridge(trn,test,st,se,kind,lam):
    # All means, scales and median are calculated on training sources.
    mean=trn.mean(0);scale=np.maximum(trn.std(0),np.mean(trn.std(0))*.1+1e-4)
    a=(trn-mean)/scale; b=(test-mean)/scale
    q=a@a.T/max(1,a.shape[1]);k=b@a.T/max(1,a.shape[1]);sc=max(1e-7,np.mean(np.diag(q)))
    if kind=='rbf':
        d=np.maximum(np.diag(q)[:,None]+np.diag(q)[None,:]-2*q,0)
        e=np.maximum((b*b).mean(1)[:,None]+np.diag(q)-2*k,0)
        q=np.exp(-d/(2*sc));k=np.exp(-e/(2*sc))
    else:q/=sc;k/=sc
    q=q*(.5+.5*(st[:,None]==st[None,:]));k=k*(.5+.5*(se[:,None]==st[None,:]))
    return np.linalg.solve(q+lam*np.eye(len(q)),k.T).T


def fit(d,tr,te,dc,rc,swap=None):
    x=d['start'];dy=d['middle']-x;s=d['stage'];y=d['y']
    st=s[tr];se=s[te]
    base=stage(y,s,tr,se);yt=norm(y[tr]-stage(y,s,tr,st))
    mean=stage(dy,s,tr,se);dr=dy[tr]-stage(dy,s,tr,st)
    L=ridge(x[tr],x[te],st,se,*dc);lt=ridge(x[tr],x[tr],st,st,*dc)
    direct=base+L@yt
    M=ridge(x[tr],x[te],st,se,*rc);delta=M@dr
    if swap is not None: delta=delta[swap]
    residual=yt-lt@yt
    step=mean+delta
    def reader(test):
        weights=ridge(dy[tr],test,st,se,*rc)-ridge(dy[tr],mean,st,se,*rc)
        return weights@residual
    measured=reader(dy[te]);pred=reader(step)
    raw=reader(step);linear=ridge(dy[tr],step,st,se,'linear',rc[1])-ridge(dy[tr],mean,st,se,'linear',rc[1])
    # Local double differences only; the vehicle or a common viability offset cancels.
    var=residual.var(0)
    cov=residual.T@residual/max(1,len(residual))
    pairvar=np.maximum(var[:,None]+var[None,:]-2*cov,0);tau=np.median(pairvar[pairvar>1e-12]) if np.any(pairvar>1e-12) else 1.
    weight=pairvar/(pairvar+tau+1e-12)
    measured_direct=base+ridge(np.column_stack((x[tr],dy[tr])),np.column_stack((x[te],dy[te])),st,se,*dc)@yt
    direct_extra=(ridge(x[tr],x[te],st,se,*rc)-ridge(x[tr],np.stack([x[tr][st==j].mean(0) if (st==j).any() else x[tr].mean(0) for j in se]),st,se,*rc))@residual
    return dict(common=base,direct=direct,measured_direct=measured_direct,step=pred,observed=measured,raw=raw,
                linear=linear@residual,gate=weight,direct_extra=direct_extra,delta=delta)


def ranking(base,up,gate,gain,depth):
    initial=np.argsort(-base,axis=1,kind='stable')
    order=[]
    for line,(p,u) in enumerate(zip(base,up)):
        menu=initial[line,:min(depth,len(p))];ref=menu[0]
        s=p[menu]+gain*(u[menu]-u[ref])*gate[menu,ref]
        order.append(np.r_[menu[np.argsort(-s,kind='stable')],initial[line,len(menu):]])
    return np.stack(order)


def folds(d):
    allg=sorted(set(d['group']));s=d['stage'];g=d['group'];idx=np.arange(len(g))
    if len(allg)==2:hold=[(x,) for x in allg]
    elif len(allg)<=8:hold=list(combinations(allg,2))
    else:
        sh=sorted(allg,key=lambda k:hashlib.sha256(('drugshort'+k).encode()).digest())
        hold=[sh[j::5] for j in range(5)]
    for test in hold:
        te=idx[np.isin(g,test)];tr=idx[~np.isin(g,test)];te=te[np.isin(s[te],s[tr])]
        if len(te):yield tr,te


def measure(z,yy):
    best=yy.max(1); v=yy[np.arange(len(yy))[:,None],z]
    best3=v[:,:3].max(1)
    return np.stack([best-v[:,0],best-best3,np.isclose(best3,best,rtol=0,atol=1e-8),np.isclose(v[:,0],best,rtol=0,atol=1e-8)],1)


def lock():
    # The data units differ; normalize every development menu by its observed range.
    # Hold backgrounds out of every fit. Both stages use the same candidates and fold budget.
    data=[load('CHLA'),load('A673')]
    dev={};loss=[]
    for cfg in CONFIGS:
        val=[]
        for d in data:
            per=defaultdict(list)
            for tr,te in folds(d):
                z=fit(d,tr,te,cfg,CONFIGS[0]);y=d['y'][te];rg=np.maximum(np.ptp(y,axis=1),1e-6)
                order=np.argsort(-z['direct'],axis=1,kind='stable')
                mm=measure(order,y);score=(mm[:,0]+mm[:,1])/rg
                for g,v in zip(d['group'][te],score):per[g].append(v)
            val.append(np.mean([np.mean(a) for a in per.values()]))
        loss.append(np.mean(val))
    dc=CONFIGS[np.argmin(loss)]
    scores=defaultdict(lambda:defaultdict(list))
    for k,d in enumerate(data):
        for tr,te in folds(d):
            yy=d['y'][te];rg=np.maximum(np.ptp(yy,axis=1),1e-6);gg=d['group'][te]
            for rc in CONFIGS:
                a=fit(d,tr,te,dc,rc)
                for gain in GAINS:
                    z=ranking(a['direct'],a['step'],a['gate'],gain,3)
                    z3=ranking(a['direct'],a['step'],a['gate'],gain,6)
                    score=(measure(z,yy)[:,0]+measure(z3,yy)[:,1])/rg
                    for g,v in zip(gg,score):scores[(rc,gain)][(k,str(g))].append(v)
    def mean(a):return np.mean([np.mean([np.mean(v) for k,v in a.items() if k[0]==s]) for s in (0,1)])
    rc,gain=min(scores,key=lambda c:mean(scores[c]))
    cfg={'direct':dc,'readout':rc,'gain':gain,'development_direct_score':min(loss),'development_combined_score':mean(scores[(rc,gain)])}
    Path('frozen.json').write_text(json.dumps(cfg,indent=2));print('frozen',cfg,flush=True)


def run(name,cfg):
    d=load(name);g=d['group'];st=d['stage'];y=d['y']; row=[];res=defaultdict(list);ranks=defaultdict(list);legal=0;maxd=0.;sensitivity=[]
    for tr,te in folds(d):
        a=fit(d,tr,te,cfg['direct'],cfg['readout']);n=len(te);yy=y[te]
        ownrank={};ds=a['direct'];shape=a['gate'];ones=np.ones_like(shape); ref=np.argsort(-ds,axis=1,kind='stable')
        def save(key,z):
            ranks[key].append(z);res[key].append(measure(z,yy));ownrank[key]=z
        for k in ('common','direct','measured_direct'):
            save(k,np.argsort(-a[k],axis=1,kind='stable'))
        for dim,depth in [('top1',3),('top3',6)]:
            for head,u,gate in [('predicted','step',shape),('measured','observed',shape),('uniform contrast','raw',ones),('linear interaction','linear',shape),('direct same budget','direct_extra',shape)]:
                save(head+' '+dim,ranking(ds,a[u],gate,cfg['gain'],depth))
            # The shortlisted top1 and top3 results refer to separate, pre-registered budgets.
        wrong_score={k:np.full((n,4),np.nan) for k in ['swap top1','swap top3','measured swap top1','measured swap top3']}
        for stage in set(st[te]):
            sub=np.flatnonzero(st[te]==stage)
            if len(sub)<2:continue
            for i in sub:
                donors=sub[g[te[sub]]!=g[te[i]]]
                if not len(donors):continue
                legal+=1; maxd=max(maxd,float(np.max(abs(a['delta'][i]-a['delta'][donors]))))
                for key,u,dep in [('swap top1','step',3),('swap top3','step',6),('measured swap top1','observed',3),('measured swap top3','observed',6)]:
                    z=ranking(np.repeat(ds[i,None,:],len(donors),axis=0),a[u][donors],shape,cfg['gain'],dep)
                    wrong_score[key][i]=measure(z,np.repeat(yy[i,None,:],len(donors),axis=0)).mean(0)
        for k,v in wrong_score.items():res[k].append(v)
        z=ownrank['predicted top1']; z3=ownrank['predicted top3']
        sensitivity.extend(np.column_stack([z[:,0]!=ref[:,0],np.any(np.sort(z3[:,:3],1)!=np.sort(ref[:,:3],1),1)]).tolist())
        row.extend(te.tolist())
    idx=np.array(row);ind=g[idx]
    def summarize(vals):
        return np.mean([vals[ind==k].mean(0) for k in sorted(set(ind))],0)
    scores={};arrays={}
    for k,vv in res.items():
        v=np.concatenate(vv);arrays[k]=v;valid=np.isfinite(v[:,0]);uk=sorted(set(ind[valid]))
        scores[k]=dict(values=np.mean([v[(ind==k0)&valid].mean(0) for k0 in uk],0).tolist(),independent=len(uk),
                       group={str(k0):v[(ind==k0)&valid].mean(0).tolist() for k0 in uk}) if uk else None
    np.savez_compressed(name+'-pred.npz',rows=idx,truth=y[idx],group=ind,**arrays,**{'rank '+k:np.concatenate(v) for k,v in ranks.items()})
    sens=np.asarray(sensitivity);out=dict(independent=len(set(ind)),groups=sorted(set(map(str,ind))),rows=len(idx),menus=len(set(idx)),
        drugs=len(d['actions']),genes=d['start'].shape[1],origin_distinct=len(np.unique(d['start'],axis=0)),legal_swaps=legal,
        max_legal_predicted_delta_difference=maxd,changed_first=float(summarize(sens)[0]),changed_top3=float(summarize(sens)[1]),scores=scores,
        score_order=['top1 observed regret','top3 observed regret','best included in top3','top1 hit'])
    Path(name+'-scores.json').write_text(json.dumps(out,indent=2));print(name,{k:None if v is None else [round(q,5) for q in v['values']] for k,v in scores.items()},flush=True)


if __name__=='__main__':
    import sys
    if '--freeze' in sys.argv:lock()
    c=json.loads(Path('frozen.json').read_text())
    for name in sys.argv[1:]:
        if name!='--freeze':run(name,c)
