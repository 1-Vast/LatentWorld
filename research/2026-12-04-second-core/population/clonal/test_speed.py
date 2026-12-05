"""Held-donor forecasts of maturity with static pace or a changing latent velocity."""
from collections import defaultdict
from pathlib import Path
import json
import itertools
import numpy as np
from scipy.optimize import minimize


def histories(d):
    return [ix[np.argsort(d["time"][ix])] for clone in np.unique(d["clone"])
            if len(ix:=np.flatnonzero(d["clone"]==clone))>=2]


def trends(d,tr):
    y=d["value"];t=d["time"];pm=d["media"];raw={}
    # Each clone votes once per visit, then each training donor contributes equally.
    for med in set(pm):
        ss=tr[pm[tr]==med]
        raw[med]={}
        for day in set(t[ss]):
            i=ss[t[ss]==day];p=d["patient"][i]
            raw[med][day]=np.mean([y[i[p==g]].mean() for g in set(p)])
    universal={v:y[tr[t[tr]==v]].mean() for v in set(t[tr])}
    def curve(m,x):
        dd=raw[m] if len(raw[m]) else universal
        tt=sorted(dd);return np.interp(x,tt,[dd[j] for j in tt])
    return np.array([curve(m,x) for m,x in zip(pm,t)])


def sampling(d,tr):
    n=d["n"];ss=d["s2"];medium=d["media"]
    pool=np.sum(ss[tr]*np.maximum(n[tr]-1,0))/max(1.,np.maximum(n[tr]-1,0).sum())
    priors={m:(np.sum(ss[z]*np.maximum(n[z]-1,0))+10*pool)/(max(0.,np.maximum(n[z]-1,0).sum())+10)
            for m in set(medium) if len(z:=tr[medium[tr]==m])}
    pri=np.array([priors.get(m,pool) for m in medium])
    return (ss*np.maximum(n-1,0)+3*pri)/((np.maximum(n-1,0)+3)*n)+1e-6


def cov(par,t,kind):
    s0,s1,noise=np.exp(par[:3])
    rho=np.tanh(par[3])*.99
    u=t[:,:,None];v=t[:,None,:]
    k=s0*s0+s1*s1*u*v+rho*s0*s1*(u+v)
    k=k+noise**2*np.eye(t.shape[1])
    if kind=="fixed curve":
        k=k+(np.exp(par[4])*u*v)**2
    if kind=="changing speed":
        amp,tau=np.exp(par[4:6])
        mi=np.minimum(u,v);ma=np.maximum(u,v)
        # Covariance of displacement from an OU velocity, integrated over each true time interval.
        mass=2*tau*mi-tau*tau*(-np.expm1(-mi/tau))*(1+np.exp(-(ma-mi)/tau))
        k=k+amp**2*mass
    return k


def fit(d,pathlist,tr,kind,mu,var):
    bins={}
    for length in sorted(set(map(len,pathlist))):
        rr=np.stack([r for r in pathlist if len(r)==length])
        t=(d["time"][rr]-d["time"][rr[:,:1]])/4
        y=d["value"][rr]-mu[rr]
        n=var[rr]
        p=d["patient"][rr[:,0]]
        bins[length]=t,y,n,np.array([1/np.sum(d["patient"][tr]==g) for g in p])
    start=[-2.,-2.4,-3.6,0.]
    if kind=="fixed curve":start.append(-3.5)
    if kind=="changing speed":start.extend([-2.3,-.6])
    bounds=[(-7,0.),(-7,0.),(-7,-.9),(-3.5,3.5)]
    if kind=="fixed curve":bounds.append((-7,0.))
    if kind=="changing speed":bounds.extend([(-7,0.),(-3,2)])
    def loss(par):
        value=0.;denom=0.
        for k,(t,y,n,w) in bins.items():
            V=cov(par,t,kind)+n[:,:,None]*np.eye(k)
            sign,logdet=np.linalg.slogdet(V)
            if np.any(sign!=1):return 1e6
            e=np.linalg.solve(V,y[...,None]).squeeze(-1)
            value+=w@((e*y).sum(1)+logdet);denom+=w.sum()
        return value/denom+1e-5*np.sum((par-np.array(start))**2)
    opt=minimize(loss,start,method="L-BFGS-B",bounds=bounds,options=dict(maxiter=65,ftol=2e-8))
    return opt.x,bool(opt.success)


def prediction(d,rows,mu,var,kind,par):
    t=(d["time"][rows]-d["time"][rows[:,:1]])/4
    K=cov(par,t,kind)+var[rows][:,:,None]*np.eye(3)
    u=d["value"][rows]-mu[rows]
    open0=mu[rows[:,2]]+K[:,2,0]/K[:,0,0]*u[:,0]
    restart=mu[rows[:,2]]+K[:,2,1]/K[:,1,1]*u[:,1]
    # Remove the present position's linear information about the first visit.
    old=u[:,0]-K[:,0,1]/K[:,1,1]*u[:,1]
    gain=(K[:,2,0]-K[:,2,1]*K[:,1,0]/K[:,1,1])/(K[:,0,0]-K[:,0,1]**2/K[:,1,1])
    new=restart+gain*old
    var2=K[:,2,2]-K[:,2,1]**2/K[:,1,1]-gain**2*(K[:,0,0]-K[:,0,1]**2/K[:,1,1])
    l=.5*(np.log(2*np.pi*var2)+(new-d["value"][rows[:,2]])**2/var2)
    return {"open":open0,"updated":new,"skip speed":restart},old,gain,l


def direct_features(d,rows,both):
    a,b,c=rows.T;t0,t1,t2=d["time"][rows].T
    med=d["media"][a]
    ff=[d["value"][a,None],np.log1p(d["n"][a,None]),d["summary"][a],
        (t0/10)[:,None],((t1-t0)/4)[:,None],((t2-t1)/4)[:,None],
        *( (med==k)[:,None] for k in sorted(set(d["media"]))) ]
    if "rna" in d:ff.append(d["rna"][a])
    if both:
        speed=(d["value"][b]-d["value"][a])/(t1-t0)
        ff.extend([d["value"][b,None],speed[:,None],d["summary"][b],np.log1p(d["n"][b,None])])
        if "rna" in d:ff.append(d["rna"][b])
    return np.column_stack(ff)


def ridgegrid(x,y,train,test):
    mu=x[train].mean(0);scale=np.maximum(x[train].std(0),.05)
    A=(x[train]-mu)/scale;B=(x[test]-mu)/scale
    G=A@A.T/A.shape[1];V=B@A.T/A.shape[1]
    dist=np.maximum(0,np.diag(G)[:,None]+np.diag(G)[None,:]-2*G)
    cross=np.maximum(0,(B*B).mean(1)[:,None]+np.diag(G)[None,:]-2*V)
    center=y[train].mean(axis=0)
    out={}
    for label,k,v in (("linear",G,V),("gaussian",np.exp(-dist),np.exp(-cross))):
        v=v-k.mean(0)[None,:]-v.mean(1)[:,None]+k.mean()
        k=k-k.mean(0)[None,:]-k.mean(1)[:,None]+k.mean()
        eig,U=np.linalg.eigh(k);left=v@U;right=U.T@(y[train]-center)
        for lam in (.1,1.,8.,64.):
            out[label+str(lam)]=np.clip(center+(left/(np.maximum(0,eig)+lam))@right,0,1)
    out["mean"]=np.broadcast_to(center,(len(test),)+np.shape(center))
    return out


def direct(d,rows,tr,te,both,response=None):
    x=direct_features(d,rows,both);y=d["value"][rows[:,2]] if response is None else response
    groups=d["patient"][rows[:,0]]
    an=sorted(set(groups[tr]));cv=defaultdict(list)
    # Up to four internal donor blocks; each available donor is assessed exactly once.
    for block in np.array_split(np.array(an),min(4,len(an))):
        held=tr[np.isin(groups[tr],block)];fit=tr[~np.isin(groups[tr],block)]
        if not len(fit) or not len(held):continue
        for k,pr in ridgegrid(x,y,fit,held).items():
            err=(pr-y[held])**2
            cv[k].extend(float(err[groups[held]==g].mean()) for g in set(groups[held]))
    best=min(cv,key=lambda k:np.mean(cv[k])) if cv else "linear8.0"
    return ridgegrid(x,y,tr,te)[best],best


def main():
    d=dict(np.load("groups.npz"))
    if Path("gene-bags.npz").exists():
        with np.load("gene-bags.npz") as z:
            assert np.array_equal(z["clone"],d["clone"]) and np.array_equal(z["time"],d["time"])
            d["rna"]=z["rna"]
    paths=histories(d)
    rows=np.array([r[j:j+3] for r in paths for j in range(len(r)-2)])
    if not len(rows):raise ValueError("No prospective physical-clone triples")
    patient=d["patient"][rows[:,0]];pred=defaultdict(list);units=defaultdict(list);trace={};full={}
    speeds={}
    for donor in sorted(set(patient)):
        te=np.where(patient==donor)[0];tr=np.where(patient!=donor)[0]
        if not len(tr):continue
        fits=[p for p in paths if d["patient"][p[0]]!=donor]
        training=np.concatenate(fits)
        mu=trends(d,training);se=sampling(d,training)
        r=rows[te];gold=d["value"][r[:,2]];fut=defaultdict(list);pr={}
        opts={};group=d["media"][r[:,0]]
        for name in ("fixed speed","fixed curve","changing speed"):
            par,conv=fit(d,fits,training,name,mu,se)
            vals,old,gain,ll=prediction(d,r,mu,se,name,par)
            opts[name]=dict(par=par.tolist(),converged=conv)
            for label,u in vals.items():pr[name+" "+label]=np.clip(u,0,1)
            if name=="changing speed":
                for ii in range(len(r)):
                    peers=np.flatnonzero((group==group[ii])&np.all(d["time"][r]==d["time"][r[ii]],1)&(np.arange(len(r))!=ii))
                    if len(peers):
                        swapped=np.clip(vals["skip speed"][ii]+gain[ii]*old[peers],0,1)
                        fut["swapped measured speed"].append(float(np.mean((gold[ii]-swapped)**2)))
                        fut["matched measured speed"].append(float((gold[ii]-np.clip(vals["updated"][ii],0,1))**2))
            full[donor+"/"+name+"/nll"]=ll
        for label,both in (("direct open",False),("direct updated",True)):
            pr[label],opts[label]=direct(d,rows,tr,te,both)
        pr["medium reference"]=mu[r[:,2]]
        h=d["time"][r];vals=d["value"][r]
        pr["raw constant speed"]=np.clip(vals[:,1]+(vals[:,1]-vals[:,0])*(h[:,2]-h[:,1])/(h[:,1]-h[:,0]),0,1)
        pr["last measured state"]=vals[:,1]
        for k,prr in pr.items():
            fut[k]=list((prr-gold)**2);full[donor+"/"+k]=prr
        for k,v in fut.items():
            if v:units[k].append([str(donor),float(np.mean(v)),len(v)])
        full[donor+"/rows"]=r; full[donor+"/truth"]=gold
        trace[str(donor)]=opts
        print(donor,len(r),flush=True)
        # Estimate consecutive pace correlation using disjoint subsets of midpoint cells.
        ok=d["n"][r[:,1]]>=2
        if ok.any():
            rr=r[ok];dt=np.diff(d["time"][rr],axis=1)
            rs=d["value"][rr]-mu[rr]
            l=d["left"][rr[:,1]]-mu[rr[:,1]];rgt=d["right"][rr[:,1]]-mu[rr[:,1]]
            u=(l-rs[:,0])/dt[:,0];v=(rs[:,2]-rgt)/dt[:,1]
            up=(rgt-rs[:,0])/dt[:,0];vp=(rs[:,2]-l)/dt[:,1]
            speeds[str(donor)]=dict(n=len(rr),split_cov=float((np.cov(u,v)[0,1]+np.cov(up,vp)[0,1])/2) if len(rr)>1 else None)
    result={k:dict(rmse=float(np.mean([v for _,v,n in vals])**.5),donors=len(vals),clones=sum(n for _,v,n in vals),
                     per_donor={g:float(np.sqrt(v)) for g,v,n in vals}) for k,vals in units.items()}
    tag="rna" if "rna" in d else "states"
    np.savez_compressed("clonal-speed-"+tag+".npz",**full)
    Path("speed-"+tag+".json").write_text(json.dumps(dict(scores=result,tuning=trace,split_speed=speeds),indent=2))
    print({k:round(v["rmse"],4) for k,v in result.items()})


if __name__=="__main__":main()
