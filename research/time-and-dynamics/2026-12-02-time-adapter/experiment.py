"""All fitting and forecasting runs on the authorized research server."""
import hashlib
import json
from pathlib import Path
import socket
import numpy as np
from panels import panels
from time_adapter import fit_clock, TimeAdapter, Belief

ROOT=Path(__file__).resolve().parent


def seeds(training,t,mode):
    n,s,g=training.shape
    vals=np.broadcast_to(t,(n,s)).astype(float).copy()
    if mode!="full":
        keep=np.zeros((n,s),bool);keep[:,[0,-1]]=True
        if mode=="sparse":keep|=np.random.default_rng(591).random((n,s))<.2
        vals[~keep]=np.nan
    ix=np.random.default_rng(73).permutation(n*s)
    return training.reshape(-1,g)[ix],vals.ravel()[ix]


def rmse(pred,truth,g,pairs):
    e=np.sqrt(np.mean((pred-truth)**2,axis=-1))
    return float(np.mean([e[g==u].mean(0).mean() for u in np.unique(g)]))


def posterior_metrics(time,mass,truth,groups):
    mu=mass@time
    cdf=np.cumsum(mass,axis=1)
    lo=time[np.argmax(cdf>=.10,axis=1)];hi=time[np.argmax(cdf>=.90,axis=1)]
    values=dict(mae=abs(mu-truth),coverage80=(lo<=truth)&(truth<=hi),width80=hi-lo)
    return {k:float(np.mean([v[groups==g].mean() for g in np.unique(groups)])) for k,v in values.items()}


def metric_panel(p,weights,mode):
    x=p.test.astype(float);t=p.times.astype(float)
    pairs=[(i,j) for i in range(len(t)) for j in range(i+1,min(i+5,len(t)))]
    truth=x[:,[j for i,j in pairs]]
    query,labels=seeds(p.fit,t,mode)
    tag=p.key+"_"+mode
    arr=dict(truth=truth,pairs=pairs,group=p.group,t=t)
    results={};postmetrics={};checks={}
    for unlabelled in ([False,True] if mode!="full" else [False]):
        kind="mixed" if unlabelled else "anchors"
        view=np.ones(len(query),bool) if unlabelled else np.isfinite(labels)
        model=fit_clock(query[view],labels[view],use_unlabelled=unlabelled)
        stem=tag+"_"+kind
        model.save(weights/(stem+".npz"))
        model=TimeAdapter.load(weights/(stem+".npz"))
        # Training-only normalization of the exploratory source-dependent speed.
        known=np.isfinite(labels)
        b=model.start(query[known]);center=(b.position*b.mass).sum(1)
        speed_norm=np.exp(np.clip(2*(center-(labels[known]-model.origin)/model.span),-.4,.4)).mean()
        got={};ps=[];edge=[];allmass=[];allwin=[]
        for i in sorted(set(i for i,j in pairs)):
            xx=x[:,i];known_b=model.start(xx,observed=t[i])
            inferred=model.start(xx)
            uniform=model.start(xx,rna=False)
            half=int(t[i]>=(t[0]+t[-1])/2)
            w=(t[0]+half*model.span/2,t[0]+(half+1)*model.span/2)
            win=model.start(xx,window=w)
            win_only=model.start(xx,window=w,rna=False)
            mean=(inferred.mass*inferred.position).sum(1)
            point=model.start(xx,observed=model.origin+mean*model.span)
            sites=np.unique(labels[known]); u=(sites-model.origin)/model.span
            nearest=model.start(xx,observed=sites[model.evidence(xx,u).argmax(1)])
            speed=np.exp(np.clip(2*(mean-known_b.position[:,0]),-.4,.4))[:,None]/speed_norm
            # Every i,j arm below sees only the current x and declared duration.
            for j in range(i+1,min(i+5,len(t))):
                dt=t[j]-t[i]
                for name,start in (("known",known_b),("rna",inferred),("point",point),("nearest",nearest),
                                   ("prior",uniform),("window_rna",win),("window_only",win_only),("speed",known_b)):
                    z=model.advance(start,dt,"day",speed if name=="speed" else 1.)
                    got.setdefault(name,[]).append(z.mean())
                    if name=="rna":edge.append(np.sum(z.mass*(z.position>1+1e-10),axis=1))
                if i==0 and j==1:
                    part=model.advance(inferred,dt*.37,"day")
                    comp=model.advance(part,dt*.63,"day")
                    target=model.advance(inferred,dt,"day")
                    checks[kind+"_compose"]=float(abs(comp.mean()-target.mean()).max())
                    checks[kind+"_zero"]=float(abs(model.advance(inferred,0,"day").mean()-xx).max())
            allmass.append(inferred.mass);allwin.append(win.mass)
            ps.extend([float(t[i])]*len(xx))
        arr[kind+"_grid"]=model.grid
        arr[kind+"_mass"]=np.stack(allmass);arr[kind+"_window_mass"]=np.stack(allwin)
        arr[kind+"_boundary"]=np.stack(edge,axis=1)
        physical=model.origin+model.span*model.grid
        group=np.tile(p.group,len(allmass))
        postmetrics[kind]=posterior_metrics(physical,np.concatenate(allmass),ps,group)
        postmetrics[kind]["past_end_mass"]=float(np.mean(edge))
        for name,items in got.items():
            pred=np.stack(items,axis=1);arr[kind+"_"+name]=pred
            results[kind+"_"+name]=rmse(pred,truth,p.group,pairs)
        if unlabelled:
            # The same anonymous records in a different order must give the same clock.
            rev=fit_clock(query[::-1],labels[::-1],use_unlabelled=True)
            checks["anonymous_row_permutation"]=float(abs(rev.curve-model.curve).max())
        if mode=="full":
            hours=fit_clock(query[view],24*labels[view],unit="hour")
            dd=t[1]-t[0];q=x[:,0]
            checks["day_hour"]=float(abs(model.advance(model.start(q),dd,"day").mean()-
                               hours.advance(hours.start(q),24*dd,"hour").mean()).max())
    base={"persist":x[:,[i for i,j in pairs]]}
    if mode=="full":
        direct=[];stage=[]
        for i,j in pairs:
            a=p.fit[:,i].astype(float);b=p.fit[:,j].astype(float)
            center=a.mean(0); z=(a-center)/np.maximum(.05,a.std(0))/np.sqrt(a.shape[1])
            q=(x[:,i]-center)/np.maximum(.05,a.std(0))/np.sqrt(a.shape[1])
            direct.append(b.mean(0)+q@z.T@np.linalg.solve(z@z.T+.3*np.eye(len(a)),b-b.mean(0)))
            stage.append(np.broadcast_to(b.mean(0),x[:,i].shape))
        base.update(stage=np.stack(stage,1),direct=np.stack(direct,1))
    for name,pred in base.items():
        arr[name]=pred;results[name]=rmse(pred,truth,p.group,pairs)
    assert max(checks.values())<1e-7,(tag,checks)
    np.savez_compressed(ROOT/"predictions"/(tag+".npz"),**arr)
    return dict(scores=results,posterior=postmetrics,checks=checks,groups=len(np.unique(p.group)),train=len(p.fit),
                test=len(x),landmarks=int(np.isfinite(labels).sum()),total=len(labels),pairs=len(pairs))


def relative(p,weights):
    t=p.times; x=p.test.astype(float);n=len(t)
    train=p.fit.reshape(-1,p.fit.shape[-1]).astype(float)
    # No stage order, donor identity or timestamp is given to the first fit.
    train=train[np.random.default_rng(13).permutation(len(train))]
    model=fit_clock(train);v=model.phase(x)
    pair=[(i,j) for i in range(n) for j in range(i+1,min(n,i+5))]
    acc=lambda a:float(np.mean([(a[:,i]<a[:,j]).mean()+.5*(a[:,i]==a[:,j]).mean() for i,j in pair]))
    one=np.full(len(train),np.nan);one[0]=0
    assert fit_clock(train,one).unit=="relative"
    root=fit_clock(train,root=p.fit[:,0])
    q,l=seeds(p.fit,np.arange(n),"full")
    ordm=fit_clock(q,order=l);ordm.save(weights/(p.key+"_ordinal.npz"))
    assert ordm.unit=="stage"
    refused=False
    try:ordm.advance(ordm.start(x[:,0]),1,"day")
    except ValueError:refused=True
    assert refused
    out=np.stack([ordm.advance(ordm.start(x[:,i]),j-i,"stage").mean() for i,j in pair],1)
    truth=x[:,[j for i,j in pair]]
    np.savez_compressed(weights/(p.key+"_relative.npz"),center=model.center,scale=model.scale,axis=model.axis,
                        endpoints=[model.lo,model.hi],root_axis=root.axis,root_endpoints=[root.lo,root.hi])
    np.savez_compressed(ROOT/"predictions"/(p.key+"_relative.npz"),raw=v,mirror=1-v,root=root.phase(x),
                        ordinal=out,truth=truth,pairs=pair,group=p.group)
    return dict(arbitrary_order=acc(v),mirror_order=acc(1-v),root_order=acc(root.phase(x)),
                ordinal_forecast=rmse(out,truth,p.group,pair),physical_query_refused=refused)


def main():
    weights=ROOT/"weights"
    results={};rel={}
    for p in panels():
        print(p.key,flush=True)
        results[p.key]={m:metric_panel(p,weights,m) for m in ("full","ends","sparse")}
        rel[p.key]=relative(p,weights)
    out=dict(on=socket.gethostname(),protocol=hashlib.sha256((ROOT/"PROTOCOL.md").read_bytes()).hexdigest(),
             metrics=results,relative=rel)
    (ROOT/"results.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":main()
