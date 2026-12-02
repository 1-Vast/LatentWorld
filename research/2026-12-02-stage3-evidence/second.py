"""Same-priming secondary actions in independent donors, with equal-budget direct controls."""
from itertools import combinations
from core import *

ACTIONS=['IL4','IL10','MP','AZM']
PAIRS=list(combinations(range(4),2))

def fit_actions(y, cohort, cfg):
    common=y.mean(0)
    pooled=common.mean(0)
    u,s,v=np.linalg.svd(common-pooled,full_matrices=False)
    k=cfg['rank']
    avg=cfg['common']*(u[:,:k]*s[:k])@v[:k]
    by=np.stack([y[cohort==j].mean(0) for j in [0,1]])
    return cfg,avg,by-common

def diff(actions):
    return np.stack([actions[:,i]-actions[:,j] for i,j in PAIRS],axis=1)

def assess(w, group):
    cfg,avg,by=w
    return diff(avg[None]+cfg['cohort']*by[group])

def main():
    d=np.load(ARC/'donors.npz')
    names=sorted(np.unique(d['donor']))
    cohort=np.array([int(n.startswith('C')) for n in names])
    groups=np.zeros(len(names),int)
    for g in (0,1):
        ix=np.where(cohort==g)[0]
        groups[ix]=folds(np.array(names)[ix],3)
    def table(action):
        return np.stack([d['x'][(d['donor']==n)&(d['action']==action)][0] for n in names]).astype(float)
    source=table('No Tx')
    y=np.stack([table(a) for a in ACTIONS],axis=1)
    base=dict(rank=3,common=0.,cohort=0.)
    changes=[('common',1.),('common',.75),('rank',2),('cohort',.25),('rank',1),('common',.5),('cohort',.5),('common',.82),('common',.9),('cohort',.125)]
    trace=[]; held=[]
    for f in range(3):
        te=np.where(groups==f)[0];dv=np.where(groups==(f+1)%3)[0];tr=np.where(groups==(f+2)%3)[0]
        panel=np.argsort(-source[tr].var(0),kind='stable')[:256]
        local=y[:,:,panel]
        sy=source[:,panel]
        truth=diff(local)
        def dev(c):
            w=fit_actions(local[tr],cohort[tr],c)
            out=assess(w,cohort[dv])
            return w,out,err(out,truth[dv]).mean()
        cfg,steps=choose('B%d'%f,base,changes,dev)
        trace.append(steps)
        fitids=np.r_[tr,dv]
        w=fit_actions(local[fitids],cohort[fitids],cfg)
        selected=assess(w,cohort[te])
        avg=np.tile(truth[fitids].mean(0),(len(te),1,1))
        control=dict(y=truth[te],selected=selected,zero=0*avg,common=avg)
        sources={'direct':cohort[:,None].astype(float),'same_time_reference':sy}
        weights={}
        for label in list(sources)+['disjoint_assays','swapped_assays']:
            forecasts=[];wm=[]
            for i,pair in enumerate(PAIRS):
                if label in sources:
                    u=sources[label]
                else:
                    a,b=sorted(set(range(4))-set(pair))
                    u=local[:,a]-local[:,b]
                model=fit(u[fitids],truth[fitids,i],4)
                evalx=u[te]
                if label=='swapped_assays':
                    evalx=evalx.copy()
                    for group in (0,1):
                        idx=np.where(cohort[te]==group)[0]
                        evalx[idx]=evalx[np.roll(idx,1)]
                forecasts.append(pred(model,evalx));wm.append(model)
            control[label]=np.stack(forecasts,1);weights[label]=wm
        control.update(ids=np.array(names)[te],fold=np.full(len(te),f),panel=np.tile(panel,(len(te),1)))
        held.append(control)
        save_model('B%d-final'%f,(w,weights,tr,dv,te,panel))
    p={k:np.concatenate([c[k] for c in held]) for k in held[0]}
    np.savez_compressed(ROOT/'predictions/B.npz',**p)
    score={k:err(v,p['y']).mean(1) for k,v in p.items() if k not in ('y','ids','fold','panel')}
    stats={k:float(v.mean()) for k,v in score.items()}
    diffscore=score['selected']-score['common']
    boot=np.random.default_rng(12).choice(diffscore,(3000,len(diffscore)),replace=True).mean(1)
    dump('B',dict(trace=trace,n=len(names),pairs=len(PAIRS),scores=stats,selected_common_ci=np.percentile(boot,[2.5,97.5]).tolist(),
                  wins=int((diffscore<0).sum()),per_pair={k:err(p[k],p['y']).mean(0).tolist() for k in score},actions=ACTIONS))

if __name__=='__main__':main()
