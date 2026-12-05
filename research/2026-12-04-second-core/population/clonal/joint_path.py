"""Predict two observed maturity increments using only cells from the first sampling day."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
from test_speed import histories, cov, trends, sampling, direct_features


def kernels(x, train, test, rna_cols):
    def block(cols):
        mu=x[train][:,cols].mean(0);std=np.maximum(x[train][:,cols].std(0),.05)
        return (x[train][:,cols]-mu)/std,(x[test][:,cols]-mu)/std
    blocks=[block(slice(None,-rna_cols)) ,block(slice(-rna_cols,None))] if rna_cols else [block(slice(None))]
    tr=np.column_stack([a/np.sqrt(a.shape[1]*len(blocks)) for a,b in blocks])
    te=np.column_stack([b/np.sqrt(b.shape[1]*len(blocks)) for a,b in blocks])
    return tr,te


def predict(x, y, tr, te, spec, rna, subgroup=None):
    a,b=kernels(x,tr,te,rna)
    if subgroup is not None:
        sold,snew=subgroup
        mu=sold.mean();std=max(sold.std(),.005)
        a=np.column_stack([a,(sold-mu)/std])/np.sqrt(2)
        b=np.column_stack([b,(snew-mu)/std])/np.sqrt(2)
    G=a@a.T;v=b@a.T
    if spec[0]=="gaussian":
        ds=np.maximum(0,np.diag(G)[:,None]+np.diag(G)[None,:]-2*G)
        dv=np.maximum(0,(b*b).sum(1)[:,None]+np.diag(G)[None,:]-2*v)
        G=np.exp(-ds);v=np.exp(-dv)
    v=v-G.mean(0)-v.mean(1)[:,None]+G.mean()
    G=G-G.mean(0)-G.mean(1)[:,None]+G.mean()
    mu=y[tr].mean(0)
    return mu+v@np.linalg.solve(G+spec[1]*np.eye(len(tr)),y[tr]-mu)


def split_oof(ids, groups):
    uniq=np.unique(groups[ids])
    if len(uniq)>1:
        return [ids[groups[ids]==g] for g in uniq]
    return np.array_split(ids,min(4,len(ids)))


def evaluate_arm(x,y,tr,te,groups,mode,spec,rna,media):
    first=predict(x,y[:,0],tr,te,spec,rna)
    static=x[:,0]
    if mode=="simultaneous":
        return np.column_stack([first,predict(x,y[:,1],tr,te,spec,rna)]),None
    if mode=="same capacity direct":
        return np.column_stack([first,predict(x,y[:,1],tr,te,spec,rna,(static[tr],static[te]))]),None
    train1=np.empty(len(tr));pos={v:i for i,v in enumerate(tr)}
    for hold in split_oof(tr,groups):
        ff=np.setdiff1d(tr,hold)
        train1[[pos[v] for v in hold]]=predict(x,y[:,0],ff,hold,spec,rna)
    def second(query_rows, speed):
        return predict(x,y[:,1],tr,query_rows,spec,rna,(train1,speed))
    both=np.column_stack([first,second(te,first)])
    skip=np.array([train1[media[tr]==m].mean() if (media[tr]==m).any() else train1.mean() for m in media[te]])
    return both,(second,first,skip)


def main():
    d=dict(np.load("groups.npz"));rna=0
    if Path("gene-bags.npz").exists():
        with np.load("gene-bags.npz") as z:
            assert np.array_equal(z["clone"],d["clone"]) and np.array_equal(z["time"],d["time"])
            d["rna"]=z["rna"];rna=d["rna"].shape[1]
    paths=histories(d);r=np.stack([a for a in paths if len(a)==3])
    h=np.diff(d["time"][r],axis=1);truth=np.diff(d["value"][r],axis=1);y=truth/h
    groups=d["patient"][r[:,0]];media=d["media"][r[:,0]];x=direct_features(d,r,False)
    specs=[(k,l) for k in ("linear","gaussian") for l in (.1,1.,8.,64.)]
    trace={};bags=defaultdict(list);allpr={};tag="rna" if rna else "states"
    # Fit exactly the same 8 pairs of kernel and regularization on independent training experiments.
    for g in np.unique(groups):
        te=np.flatnonzero(groups==g);tr=np.flatnonzero(groups!=g)
        inner=split_oof(tr,groups)
        ph=r[te];res={};trace[g]={}
        def record(k,p,indices,weights=None):
            e=p-truth[indices]
            out=np.column_stack([np.mean(e**2,1),e[:,0]**2,e[:,1]**2,e.sum(1)**2])
            stats=np.average(out,axis=0,weights=weights)
            bags[k].append((str(g),len(np.unique(indices)),stats))
        for mode in ("simultaneous","same capacity direct","carried first speed"):
            loss=[]
            for s in specs:
                fold=[]
                for dev in inner:
                    fit=np.setdiff1d(tr,dev)
                    pr,_=evaluate_arm(x,y,fit,dev,groups,mode,s,rna,media)
                    fold.append(np.mean((pr*h[dev]-truth[dev])**2))
                loss.append(np.mean(fold))
            s=specs[int(np.argmin(loss))];trace[g][mode]=dict(spec=s,training_loss=float(min(loss)))
            pred,ctx=evaluate_arm(x,y,tr,te,groups,mode,s,rna,media)
            joint=pred*h[te];allpr[g+"/"+mode]=joint
            record(mode,joint,te)
            if ctx is None:continue
            second,first,skip=ctx
            pskip=np.column_stack([first,second(te,skip)])*h[te]
            record("skip first speed at second step",pskip,te);allpr[g+"/skip"]=pskip
            a,b=np.where((media[te,None]==media[te][None,:])&np.all(d["time"][r[te,None]]==d["time"][r[te][None,:]],axis=2)&~np.eye(len(te),dtype=bool))
            if len(a):
                ps=np.column_stack([first[a],second(te[a],first[b])])*h[te[a]]
                weights=1/np.bincount(a,minlength=len(te))[a]
                record("swapped first speed at second step",ps,te[a],weights)
                record("matched first speed exchangeable",joint[a],te[a],weights)
                allpr[g+"/swap source"]=te[b];allpr[g+"/swap target"]=te[a];allpr[g+"/swap"]=ps
        trainpaths=[a for a in paths if d["patient"][a[0]]!=g];ix=np.concatenate(trainpaths)
        ref=trends(d,ix);se=sampling(d,ix)
        opts=json.loads(Path("speed-states.json").read_text())["tuning"][g]
        for kind in ("fixed speed","fixed curve","changing speed"):
            t=(d["time"][ph]-d["time"][ph[:,:1]])/4
            K=cov(np.array(opts[kind]["par"]),t,kind)
            # Only sampling uncertainty on the observed starting visit enters this forecast.
            coeff=K[:,:,0]/(K[:,0:1,0]+se[ph[:,:1]])
            val=ref[ph]+coeff*(d["value"][ph[:,0:1]]-ref[ph[:,0:1]])
            val[:,0]=d["value"][ph[:,0]]
            pred=np.diff(np.clip(val,0,1),axis=1)
            record(kind,pred,te);allpr[g+"/"+kind]=pred
        allpr[g+"/rows"]=te;allpr[g+"/truth"]=truth[te]
    out={k:dict(experiments=len(v),clones=sum(n for g,n,s in v),
                rmse=dict(zip(("joint increments","first increment","second increment","endpoint"),
                              np.sqrt(np.mean([s for g,n,s in v],0)).tolist())),
                by_experiment={g:np.sqrt(s).tolist() for g,n,s in v}) for k,v in bags.items()}
    np.savez_compressed("joint-path-"+tag+".npz",**allpr)
    Path("joint-path-"+tag+".json").write_text(json.dumps(dict(scores=out,inner=trace,
        unit="whole experiment",order_by_experiment=["joint increments","first increment","second increment","endpoint"],
        time_known_at_prediction="planned future sample days",observed_at_prediction="first collection only"),indent=2))
    print({k:v["rmse"]["joint increments"] for k,v in out.items()})


if __name__=="__main__":main()
