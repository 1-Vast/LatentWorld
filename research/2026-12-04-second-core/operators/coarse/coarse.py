"""Hold real co-cultures out of fits to fluorescent single-lineage expansion."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit,logit
from scipy.spatial.distance import cdist

SRC=Path(os.environ.get("EMOND_ROOT","/root/autodl-tmp/lcw_temporal_lineage.TiIUlxdk/drug/ecology"))
sys.path.insert(0,str(SRC))
from audit import load_raw
from composition import CALIBRATION,TIMES,schedules

PATHS=schedules()
EXCLUDE={"MCF7_DoxoR":set(range(8,14)),"MCF7_PacliR":set(),"T47D_PacliR":set(range(8,14))}


def load(line):
    path=SRC/'authors/Validation/_Excel'/(line+'_master_fluorescence_results.xlsx')
    a=load_raw(path)
    assert a.shape==(26,5,3,3,9)
    slope,offset=map(np.asarray,CALIBRATION[line])
    n=10.**offset[None,None,None,:,None]*a[:,:,:,1:,:]**slope[None,None,None,:,None]
    valid=(a[:,:,:,0,:]>0)
    pure=np.full((26,9,2),np.nan)
    truth=np.full((26,3,9,2),np.nan)
    p0=np.full((26,3),np.nan)
    support=np.zeros((26,5,9),int)
    for i in set(range(26))-EXCLUDE[line]:
        for m in range(5):
            mix=0<m<4
            cols=[0,1] if mix else [int(m==4)]
            v=valid[i,m] & np.all(n[i,m][:,cols,:]>0,axis=1)
            if mix and v[:,0].sum()>=2:
                initial=n[i,m][v[:,0],:,0].mean(0)
                p0[i,m-1]=initial[1]/initial.sum()
            for j in range(9):
                paired=v[:,0] & v[:,j]
                support[i,m,j]=paired.sum()
                if paired.sum()<2:continue
                n0=n[i,m][paired,:,0].mean(0)
                future=n[i,m][paired,:,j].mean(0)
                if mix:
                    truth[i,m-1,j]=[np.log(future.sum()/n0.sum()),future[1]/future.sum()]
                else:
                    c=cols[0]
                    pure[i,j,c]=np.log(future[c]/n0[c])
    return dict(line=line,pure=pure,p0=p0,y=truth,support=support)


def compose(p,loggrowth):
    masses=np.exp(loggrowth)*[1-p,p]
    return np.array([np.log(masses.sum()),masses[1]/masses.sum()])


def from_coords(v,p):
    return np.array([v[0],expit(v[1]+logit(p))])


def coords(y,p):
    return np.array([y[0],logit(y[1])-logit(p)])


def week_growth(pure,path,j):
    total=np.zeros(2)
    use=np.zeros(8)
    for week,a in enumerate(path):
        q=2*week
        if j<=q:break
        k=min(q+2,j)
        total+=pure[a,k]-pure[a,q]
        use[a]+=TIMES[k]-TIMES[q]
    return total,use/28.


def strong_data(d,held_ratio):
    out=[]
    for i in range(8):
        for m in set(range(3))-{held_ratio}:
            p=d['p0'][i,m]
            for j in range(1,9):
                g,u=week_growth(d['pure'],PATHS[i],j)
                feat=np.r_[p,TIMES[j]/28,g,u]
                y=d['y'][i,m,j]
                if np.isfinite(np.r_[feat,y]).all():
                    out.append((feat,coords(y,p),coords(compose(p,g),p)))
    return np.array([r[0] for r in out]),np.array([r[1] for r in out]),np.array([r[2] for r in out])


def fit(data):
    x,y,b=data
    center=x.mean(0)
    scale=np.maximum(x.std(0),.1)
    z=(x-center)/scale
    norm=max(1,np.count_nonzero(x.std(0)>1e-10))
    kernel=lambda h: np.exp(-cdist(h,z,'sqeuclidean')/(2*norm))
    k=kernel(z)
    weights=[]
    for target in [y,y-b]:
        mu=target.mean(0)
        v=np.linalg.solve(k+.1*np.eye(len(k)),target-mu)
        weights.append((mu,v))
    lin=z.T@z+np.eye(z.shape[1])
    b0=np.mean(y-b,axis=0)
    bl=np.linalg.solve(lin,z.T@(y-b-b0))
    def predict(row):
        t=(row-center)/scale
        h=kernel(t[None,:])[0]
        return [mu+h@v for mu,v in weights]+[b0+t@bl]
    return predict


def metrics(rows):
    if not rows:return {}
    group=sorted({r['cond'] for r in rows})
    methods=rows[0]['pred']
    result={}
    for name in methods:
        mses=[]
        for k in group:
            errors=np.array([np.array(r['pred'][name])-r['y'] for r in rows if r['cond']==k])
            mses.append(np.mean(errors**2,axis=0))
        v=np.sqrt(np.mean(mses,axis=0))
        result[name]=dict(log_growth=float(v[0]),fraction=float(v[1]))
    return dict(rows=len(rows),conditions=len(group),metrics=result)


def main():
    panels={k:load(k) for k in CALIBRATION}
    output={}
    code={}
    for line,d in panels.items():
        leave=[strong_data(d,h) for h in range(3)]
        models=[fit(x) for x in leave]
        xfer=[]
        for h in range(3):
            other=[strong_data(e,h) for k,e in panels.items() if k!=line]
            xfer.append(fit([np.concatenate([a[q] for a in other]) for q in range(3)]))
        known=[]; forecast=[]
        for i in sorted(set(range(26))-EXCLUDE[line]):
            for h in range(3):
                p=d['p0'][i,h]
                for j in range(1,9):
                    y=d['y'][i,h,j]
                    if not np.isfinite(np.r_[y,p]).all():continue
                    def add(dst,v):
                        if np.isfinite(list(v.values())).all():
                            dst.append(dict(cond=i+1,ratio=(h+1)*.25,day=int(TIMES[j]),p0=float(p),y=y.tolist(),
                                            pred={k:a.tolist() for k,a in v.items()}))
                    qs=d['pure'][i,j]
                    others=sorted(set(range(3))-{h})
                    b=compose(p,qs)
                    vals={}; nominal=(h+1)*.25
                    if np.isfinite(qs).all():
                        vals['fixed_fraction_mass_sum']=np.array([b[0],p])
                        vals['pure_mass']=b
                        vals['nominal_pure_mass']=compose(nominal,qs)
                        vals['fixed_fraction_log_mixture']=np.array([np.dot([1-p,p],qs),p])
                        vals['no_change']=np.array([0.,p])
                        pos=d['p0'][i,others]
                        oy=d['y'][i,others,j]
                        if np.isfinite(np.r_[pos,oy.ravel()]).all() and abs(pos[1]-pos[0])>1e-8:
                            targets=np.array([coords(v,r) for v,r in zip(oy,pos)])
                            base=np.array([coords(compose(r,qs),r) for r in pos])
                            inter=targets[0]+(p-pos[0])/(pos[1]-pos[0])*(targets[1]-targets[0])
                            vals['mix_linear']=from_coords(inter,p)
                            shape=pos*(1-pos)
                            beta=shape@(targets-base)/(shape@shape)
                            vals['mix_quadratic']=from_coords(coords(b,p)+p*(1-p)*beta,p)
                            add(known,vals)
                    if i<8:continue
                    g,u=week_growth(d['pure'],PATHS[i],j)
                    feat=np.r_[p,TIMES[j]/28,g,u]
                    if not np.isfinite(feat).all():continue
                    b=compose(p,g)
                    bc=coords(b,p)
                    v=dict(pure_mass=b,fixed_fraction=np.array([b[0],p]))
                    for label,model in [('same',models[h]),('other',xfer[h])]:
                        direct,resid,linear=model(feat)
                        v[label+'_direct']=from_coords(direct,p)
                        v[label+'_residual']=from_coords(bc+resid,p)
                        v[label+'_linear_residual']=from_coords(bc+linear,p)
                    add(forecast,v)
        output[line]={'excluded_one_based':[i+1 for i in sorted(EXCLUDE[line])]}
        for label,rows in [('known_schedule',known),('new_schedule',forecast)]:
            output[line][label]={tag:metrics([r for r in rows if f(r)]) for tag,f in [
                ('day28',lambda r:r['day']==28),('all',lambda r:True),
                ('day28_continuous',lambda r:r['day']==28 and r['cond']<=8),
                ('day28_switch',lambda r:r['day']==28 and r['cond']>8)]}
            code[line+'.'+label]=rows
        output[line]['eligible_mixed_wells_d28']=int(d['support'][:,1:4,-1].sum())
        output[line]['eligible_mixture_cells_d28']=int(np.isfinite(d['y'][:,:,-1,0]).sum())
        output[line]['mean_D0_measured_fraction']=np.nanmean(d['p0'],axis=0).tolist()
    Path('scores.json').write_text(json.dumps(output,indent=2,allow_nan=False))
    Path('predictions.json').write_text(json.dumps(code,allow_nan=False))
    print({k:{j:q[j]['day28'] for j in ['known_schedule','new_schedule']} for k,q in output.items()})


if __name__=='__main__':
    main()
