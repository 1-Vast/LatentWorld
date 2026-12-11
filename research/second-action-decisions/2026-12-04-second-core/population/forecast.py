"""Learn the push-forward of distributional deviations in stage percentile coordinates."""
from pathlib import Path
import itertools,json
import numpy as np
from scipy.fft import dct
from scipy.spatial.distance import cdist
from prepare import LEVEL


def rows_by_origin(d):
    idx={(x,int(t)):i for i,(x,t) in enumerate(zip(d["ids"],d["time"]))}
    days=d["days"]
    for a,b,c in zip(days,days[1:],days[2:]):
        rows=[[idx[x,t] for t in (a,b,c)] for x in sorted(set(d["ids"])) if all((x,t) in idx for t in (a,b,c))]
        yield (int(a),int(b),int(c)),np.array(rows)


def avg(loss,groups):
    return np.mean([loss[groups==g].mean() for g in set(groups)])


def kernels(views,train,test):
    gs=[]; vs=[]
    for view in views:
        x=view.reshape(len(view),-1);mu=x[train].mean(0);sd=np.maximum(x[train].std(0),.1)
        x=(x-mu)/sd
        g=x[train]@x[train].T/x.shape[1]; v=x[test]@x[train].T/x.shape[1]
        gs.append(g);vs.append(v)
    k=np.mean(gs,axis=0);t=np.mean(vs,axis=0)
    d=np.diag(k)[:,None]+np.diag(k)[None,:]-2*k
    # Test diagonal cancels when centering a linear kernel but is needed for RBF.
    selfd=np.mean([np.mean(((v.reshape(len(v),-1)[test]-v.reshape(len(v),-1)[train].mean(0))/np.maximum(v.reshape(len(v),-1)[train].std(0),.1))**2,axis=1) for v in views],axis=0)
    dt=selfd[:,None]+np.diag(k)[None,:]-2*t
    yield "lin",k,t
    for width in (.3,1.5):
        g=np.exp(-np.maximum(d,0)/width);v=np.exp(-np.maximum(dt,0)/width)
        yield "rbf"+str(width),g,v


def kpred(views,y,train,test,settings=None):
    target=y.reshape(len(y),-1)
    center=target[train].mean(0)
    for kern,g,v in kernels(views,train,test):
        if settings and not settings.startswith(kern+"/"): continue
        v=v-g.mean(0)[None,:]-v.mean(1)[:,None]+g.mean()
        g=g-g.mean(0)[None,:]-g.mean(1)[:,None]+g.mean()
        e,u=np.linalg.eigh(g)
        left=v@u;right=u.T@(target[train]-center)
        for lam in (.05,.5,4,32):
            name=kern+"/"+str(lam)
            if settings is None or settings==name:
                pred=center+(left/(np.maximum(e,0)+lam))@right
                yield name,pred.reshape((len(test),)+y.shape[1:])


def rankfit(source,target,tr,alpha,penalty):
    s=source[tr].mean(0);t=target[tr].mean(0)
    x=(source[tr]-s).reshape(-1,len(LEVEL));y=(target[tr]-t).reshape(-1,len(LEVEL))
    C=dct(np.eye(len(LEVEL)),norm="ortho")
    low=C@np.diag(np.exp(-alpha*np.arange(len(LEVEL))**2))@C.T
    g=x.T@x/len(x)
    mat=np.linalg.solve(g+penalty*np.eye(len(g)),x.T@y/len(x)+penalty*low)
    return s,t,mat


def advance(state,fit):
    s,t,mat=fit
    return np.sort(np.clip(t+(state-s)@mat,0,1),axis=-1)


def decode(ranks,ref,grid):
    return np.stack([np.stack([np.interp(r,grid,q) for r,q in zip(v,ref)]) for v in ranks])


def rollswap(mid,source,reference,groups):
    # Preserve every origin. Exchange only deviations from unchanged origin rank.
    change=mid-source
    swapped=change.copy();usable=np.zeros(len(mid),bool)
    for g in np.unique(groups):
        i=np.where(groups==g)[0]
        if len(i)>1:
            swapped[i]=change[np.roll(i,1)]
            usable[i]=True
    return np.sort(np.clip(source+swapped,0,1),axis=-1),usable


def path_predictions(d,days,rows,tr,te):
    a,b,c=rows.T
    q=d["q"];r=d["rank"];grid=d["grid"];ref=d["ref"][int(np.where(d["days"]==days[2])[0][0])]
    result={};alt={}
    def put(fam,k,v): result[fam,k]=v
    f=[d["mean"][a],q[a]]
    zero=np.broadcast_to(q[c[tr]].mean(0),q[c[te]].shape)
    put("common","fixed",zero)
    for gamma in (0,.25,.5,.75,1):
        mend=r[c[tr]].mean(0)+gamma*(r[a[te]]-r[a[tr]].mean(0))
        put("static rank",str(gamma),decode(np.sort(mend,-1),ref,grid))
    for views,label in [(f,"direct"),([q[a]],"direct shape"),([d["mean"][a]],"direct RNA")]:
        for k,p in kpred(views,q[c],tr,te):
            put(label,k,np.sort(p,-1))
    for alpha,pen in itertools.product((0,.1,1),(.0001,.01,.1,1.)):
        key=f"{alpha}/{pen}"
        first=rankfit(r[a],r[b],tr,alpha,pen)
        second=rankfit(r[b],r[c],tr,alpha,pen)
        mid=advance(r[a[te]],first)
        end=decode(advance(mid,second),ref,grid)
        put("rank rollout",key,end)
        same=rankfit(r[a],r[c],tr,alpha,pen)
        put("rank direct",key,decode(advance(r[a[te]],same),ref,grid))
        group=d["group"][a[te]]
        swap,ok=rollswap(mid,r[a[te]],first[1],group)
        skipped=np.clip(first[1]+r[a[te]]-first[0],0,1)
        alt[key]={"own":end,"skip":decode(advance(skipped,second),ref,grid),"swapped":decode(advance(swap,second),ref,grid),
                  "restart":decode(advance(r[b[te]],second),ref,grid),"eligible":ok,"mid":mid}
    # Standard two-stage ridge in measured quantile coordinates using the same measured bags.
    # The second call reads its own generated quantiles for the held-out rows.
    for name,mid in kpred(f,q[b],tr,te):
        if not name.startswith("lin"):continue
        qo=q[b].copy();qo[te]=mid
        for n2,pred in kpred([qo],q[c],tr,te):
            if n2.startswith("lin"):put("ordinary rollout",name+"/"+n2,np.sort(pred,-1))
    return result,alt


def choose(pred,truth,groups):
    selected={}
    for fam in sorted({x[0] for x in pred}):
        ss={k[1]:avg(((v-truth)**2).reshape(len(truth),-1).mean(1),groups) for k,v in pred.items() if k[0]==fam}
        selected[fam]=min(ss,key=ss.get)
    return selected


def summarize(records):
    per_culture={}
    for g,models in records:
        for k,e in models.items():per_culture.setdefault(k,{}).setdefault(str(g),[]).append(float(e))
    return {m:{"RMSE":float(np.mean([np.mean(v) for v in camps.values()])**.5),
               "culture_RMSE":{g:float(np.mean(e)**.5) for g,e in camps.items()}} for m,camps in per_culture.items()}


def run(name):
    d=np.load(name+"-features.npz")
    configs={};rec=[];allpred={}
    for days,rows in rows_by_origin(d):
        a,b,c=rows.T;roles=d["split"][a]; gr=d["group"][a]
        tr,va,te=[np.where(roles==s)[0] for s in ("train","val","test")]
        if min(map(len,(tr,va,te)))<1:continue
        # Whole culture labels are unique to one split per study.
        assert not set(gr[tr])&set(gr[te])
        val,unused=path_predictions(d,days,rows,tr,va)
        choice=choose(val,d["q"][c[va]],gr[va])
        configs[str(days)]=choice
        pred,alt=path_predictions(d,days,rows,tr,te)
        key=choice["rank rollout"];other=alt[key]
        selected={fam:pred[fam,k] for fam,k in choice.items()}
        selected.update({"skip":other["skip"],"swapped":other["swapped"],"restart":other["restart"]})
        truth=d["q"][c[te]]
        l={fam:((v-truth)**2).reshape(len(te),-1).mean(1) for fam,v in selected.items()}
        # Also compare projected outcome shapes after removing each predicted program's median.
        l.update({"centered "+fam:(((v-v[:,:,3:4])-(truth-truth[:,:,3:4]))**2).mean((1,2)) for fam,v in selected.items()})
        for i,g in enumerate(gr[te]):
            rec.append((g,{k:v[i] for k,v in l.items()}))
        tag=str(days[0]);allpred.update({tag+"/"+k:v for k,v in {**selected,"truth":truth,"ids":d["ids"][a[te]],"group":gr[te],"shuffle_valid":other["eligible"]}.items()})
    np.savez_compressed(name+"-rank-forecast.npz",**allpred)
    result={"configs":configs,"scores":summarize(rec)}
    Path(name+"-rank.json").write_text(json.dumps(result,indent=2))
    print(name,{k:round(v["RMSE"],5) for k,v in result["scores"].items() if not k.startswith("centered")},flush=True)

if __name__=="__main__":
    for panel in ("Cuomo","Jerber"):run(panel)
