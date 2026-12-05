"""Reporters of developmental progress, phase-type residence, and an age-specific bypass."""
import json
from pathlib import Path
from collections import defaultdict
import h5py
import numpy as np
import pandas as pd
from scipy.linalg import eigh
from scipy.special import expit,softmax
from scipy.optimize import minimize
from forecast import kpred,avg,rows_by_origin
from prepare import DATA

ROOT=Path("/root/autodl-tmp")
CAT=ROOT/"lcw_corpora_20261204/catalog/genes.tsv"
EDGES={"Cuomo":[(0,1),(1,2)], "Jerber":[(0,1),(0,3),(1,2),(1,3)],
       "CD34":[(0,1),(0,2)]}


def expm(q):
    """CTMC by uniformization; stable for close or identical phase exit rates."""
    rate=float(np.max(-np.diag(q)))
    eye=np.eye(len(q))
    if rate<1e-14:return eye
    chunks=max(1,int(np.ceil(rate/4)))
    dt=rate/chunks
    jump=eye+q/rate
    value=np.exp(-dt)*eye;result=value.copy()
    for j in range(1,44):
        value=value@jump*(dt/j)
        result+=value
    return np.linalg.matrix_power(result,chunks)


def observed_bags(panel):
    d=dict(np.load(panel+"-features.npz"))
    with np.load(DATA) as f:
        times=f["source_time_hours"]; final=times+f["elapsed_hours"];bags={}
        targets=[("source",times),("target",final)]
        r=np.where(f["background_id"]==panel)[0]
        mask=f["source_observed"][r[0]];track=f["trajectory_id"]
        for key,t in targets:
            cell=f[key+"_x"];valid=f[key+"_valid"]
            for i in r:bags[track[i],int(t[i])]=cell[i,valid[i]][:,mask]
    manifest=pd.read_csv(DATA.parent/"cell_manifest.tsv.gz",sep="\t")
    ids={g:v.sort_values("position").cell_id.values for g,v in manifest[manifest.study==panel].groupby("population_id")}
    if panel=="Cuomo":
        ref=pd.read_csv(ROOT/"datatset/Cuomo 2020/cell_metadata_cols.tsv",sep="\t",usecols=["cell_name","princ_curve_scaled01"])
        labels=dict(zip(ref.cell_name,np.digitize(ref.princ_curve_scaled01,[1/3,2/3])))
    else:
        with h5py.File(ROOT/"datatset/Jerber 2021/all_timepoints_subsampled.h5") as h:
            obs=h["obs"][:]
            cat=h["uns/celltype_categories"].asstr()[:]
            classes={"FPP":0,"P_FPP":0,"P_Sert":1,"NB":1,"Astro":3,"Epen1":3,"Epen2":3}
            labels=dict(zip(obs["index"].astype(str),[classes.get(cat[j],2) for j in obs["celltype"]]))
    cells=[];ys=[]
    for g,t in zip(d["ids"],d["time"]):
        x=bags[g,int(t)]
        cells.append((x-d["raw_mean"])/d["raw_scale"]@d["pcs"])
        ys.append(np.array([labels[b] for b in ids[g+"/D"+str(int(t)//24)]]))
        assert len(x)==len(ys[-1])
    return d,cells,ys


def external(hold, *, reporter="author"):
    with np.load(ROOT/"lcw_three_tests_20261202a/multiome.npz") as f:
        vocab=np.load(DATA)["feature_names"]
        genes,_,jx=np.intersect1d(vocab,f["gene"],return_indices=True)
        x=f["x"][:,:,:64,:][:,:,:,jx].reshape(12,64,len(genes))
        donors=np.repeat(f["donor"].astype(str),3);time=np.tile(f["days"]*24,4)
    tr=donors!=str(hold);train=x[tr].reshape(-1,len(genes))
    center=train.mean(0);sd=np.maximum(train.std(0),.15);a=(train-center)/sd
    e,v=eigh(a.T@a/len(a),subset_by_index=(len(genes)-12,len(genes)-1))
    pcs=v[:,::-1]/e[::-1]**.5
    cells=[(bag-center)/sd@pcs for bag in x]
    symbol=dict(np.loadtxt(CAT,skiprows=1,dtype=str))
    terms=[["HOPX"],["LYZ","S100A8","FCER1G","TYROBP"],["HBA1","HBA2","HBB"]]
    ix={symbol[g]:i for i,g in enumerate(genes)}
    # Standardization by training cells only; zero or near-zero markers keep a bounded influence.
    z=(x-center)/np.maximum(.4,sd);s=np.stack([z[:,:,[ix[k] for k in fam]].mean(2) for fam in terms],2)
    y=s.argmax(2)
    if reporter=="author":
        yy=np.load("CD34-author-classes.npz")
        assert np.array_equal(yy["donors"],donors) and np.array_equal(yy["time"],time)
        y=yy["label"]
    return dict(ids=donors,time=time,days=np.unique(time),group=donors,mean=x.mean(1),
                split=np.where(tr,"train","test"),q=np.stack([np.quantile(v,[.05,.15,.3,.5,.7,.85,.95],axis=0).T for v in cells])),cells,y


def train_observer(d,cells,y):
    K=max(max(v) for v in y)+1
    train=np.where(d["split"]=="train")[0]
    x=np.vstack([cells[g] for g in train]);c=np.concatenate([y[g] for g in train])
    xt=np.column_stack([x,np.ones(len(x))]); eye=np.eye(K);label=eye[c]
    w=np.concatenate([np.full(len(cells[g]),1/(len(train)*len(cells[g]))) for g in train])
    def fun(theta):
        W=theta.reshape(xt.shape[1],K);pr=softmax(xt@W,axis=1)
        loss=-w@np.log(np.maximum(pr[np.arange(len(c)),c],1e-12))+.003*np.sum(W[:-1]**2)
        grad=xt.T@(w[:,None]*(pr-label));grad[:-1]+=.006*W[:-1]
        return loss,grad.flatten()
    opt=minimize(fun,np.zeros((xt.shape[1],K)).ravel(),jac=True,method="L-BFGS-B",options={"maxiter":150})
    W=opt.x.reshape(xt.shape[1],K)
    clock=np.concatenate([np.full(len(cells[g]),d["time"][g]) for g in train])
    clock=(clock-clock.mean())/max(1.,clock.std())
    clocks=[]
    for j in range(K):
        take=c==j
        if sum(take)<15:
            clocks.append(None);continue
        ww=w[take]/w[take].sum();xx=x[take];yy=clock[take];mu=ww@xx
        beta=np.linalg.solve(((xx-mu).T*ww)@(xx-mu)+.25*np.eye(xx.shape[1]),(xx-mu).T@(ww*(yy-ww@yy)))
        l,h=np.quantile((xx-mu)@beta,[1/3,2/3])
        clocks.append((mu,beta,l,h))
    state=[];truth=[];correct=[];reliability=defaultdict(list)
    for idx,(v,obs) in enumerate(zip(cells,y)):
        pp=softmax(np.column_stack([v,np.ones(len(v))])@W,axis=1)
        q=[]
        for j,clockmodel in enumerate(clocks):
            if clockmodel is None:
                pf=np.ones((len(v),3))/3
            else:
                mu,beta,l,h=clockmodel
                z=(v-mu)@beta;spread=max(.025,.18*(h-l))
                a,b=expit((z-l)/spread),expit((z-h)/spread)
                pf=np.column_stack([1-a,a-b,b])
            q.append((pp[:,j,None]*pf).mean(0))
        state.append(np.stack(q));truth.append(np.bincount(obs,minlength=K)/len(obs))
        correct.append(np.mean(pp.argmax(1)==obs))
    return np.array(state),np.array(truth),np.array(correct)


def unitweights(ids):
    return np.array([1/(len(set(ids))*np.sum(ids==g)) for g in ids])


def generator(theta,edges,stages,shape):
    rates=np.exp(theta);n=stages*shape;q=np.zeros((n,n))
    for a in range(stages):
        parts=[(rate,b) for rate,(aa,b) in zip(rates,edges) if aa==a]
        v=sum(rate for rate,b in parts)*shape
        if not v:continue
        for j in range(shape-1):q[a*shape+j,a*shape+j+1]=v
        for rate,b in parts:q[(a+1)*shape-1,b*shape]=rate*shape
    q-=np.diag(q.sum(1))
    return q


def prefit(d,x,Y,edges,shape,fully_connected=False):
    n,K,old=x.shape;hlist=[];src=[];dst=[];gr=[]
    m={(g,int(t)):i for i,(g,t) in enumerate(zip(d["ids"],d["time"]))}
    days=d["days"]
    for g in sorted(set(d["ids"][d["split"]=="train"])):
        for t,h in zip(days,np.diff(days)):
            if (g,t) in m and (g,t+h) in m:
                i=m[g,t]; j=m[g,t+h];src.append(i);dst.append(j);hlist.append(h);gr.append(d["group"][i])
    scale=np.median(hlist);h=np.array(hlist)/scale;w=unitweights(np.array(gr))
    u=x if shape==old else x.sum(2,keepdims=True)
    v=u.reshape(n,-1)[src]
    y=Y[dst]
    if fully_connected:edges=[(a,b) for a in range(K) for b in range(K) if a!=b]
    def loss(par):
        G=generator(par,edges,K,shape);pr=np.zeros_like(y)
        for t in np.unique(h):
            ids=h==t
            pr[ids]=(v[ids]@expm(G*t)).reshape((-1,K,shape)).sum(2)
        return w@((pr-y)**2).mean(1)+.00005*np.mean((par+1.)**2)
    opt=minimize(loss,-np.ones(len(edges)),method="L-BFGS-B",bounds=[(-5,3)]*len(edges),options={"maxiter":160,"ftol":1e-13})
    return dict(matrix=generator(opt.x,edges,K,shape)/scale,rates=np.exp(opt.x)/scale,
                edges=edges,success=bool(opt.success),K=K,k=shape)


def shrink_to_simplex(p):
    p=np.maximum(p,0.); return p/np.maximum(p.sum(-1,keepdims=True),1e-9)


def run_panel(panel,d,cells,y,fold,external_cfg=None):
    src,truth,correct=train_observer(d,cells,y)
    K=truth.shape[1]
    age=prefit(d,src,truth,EDGES[panel],3)
    markov=prefit(d,src,truth,EDGES[panel],1)
    free=prefit(d,src,truth,EDGES[panel],1,True)
    meta={k:{"converged":v["success"],"edge_rate_per_hour":v["rates"].tolist(),"edge":v["edges"]} for k,v in
          (("residence",age),("ordinary",markov),("free",free))}
    meta["origin_observer_macro_acc"]=float(np.mean(correct[d["split"]=="test"]))
    errors=defaultdict(lambda:defaultdict(list));pred={};cfgs={};ranks={};gather=[]
    for (h0,h1,h2),rows in rows_by_origin(d):
        a,b,c=rows.T;gr=d["group"][a];split=d["split"][a];tr,va,te=[np.where(split==k)[0] for k in ("train","val","test")]
        if not len(te) or not len(tr):continue
        view=src[a]; current=view.sum(-1); actual=truth[c];n=len(a);allrows=np.arange(n)
        R=age["matrix"];P=expm((h1-h0)*R);S=expm((h2-h1)*R)
        m=(view.reshape(n,-1)@P).reshape(n,K,3)
        marg=m.sum(2);inside=m/np.maximum(1e-12,marg[:,:,None])
        own=(m.reshape(n,-1)@S).reshape(n,K,3).sum(2)
        directage=(view.reshape(n,-1)@expm((h2-h0)*R)).reshape(n,K,3).sum(2)
        assert np.max(abs(own-directage))<2e-10
        W=unitweights(gr[tr]);mean_m=(W@m[tr].reshape(len(tr),-1)).reshape(K,3)
        default=mean_m/np.maximum(1e-12,mean_m.sum(1,keepdims=True))
        def cont(conditional,idx):
            return ((conditional*marg[idx,:,None]).reshape(len(idx),-1)@S).reshape(len(idx),K,3).sum(2)
        source_age=view/np.maximum(1e-12,current[:,:,None])
        reference_shift=np.tensordot(W,inside[tr]-source_age[tr],axes=1)
        bypass=shrink_to_simplex(source_age+reference_shift)
        res={"RNA age chain":own,"age reset to training midpoint":cont(np.broadcast_to(default,m.shape),allrows),
             "skip age update":cont(bypass,allrows),"source measured fraction persistence":current,
             "memoryless Markov":current@expm((h2-h0)*markov["matrix"]),
             "unrestricted Markov":current@expm((h2-h0)*free["matrix"]),
             "training stage mean":np.broadcast_to(W@actual[tr],actual.shape)}
        opt={}
        for f,views in {"full direct":[d["mean"][a],d["q"][a],view],
                        "age direct":[view],"static progress":[current]}.items():
            pp={k:shrink_to_simplex(p) for k,p in kpred(views,actual,tr,allrows)}
            pp["common"]=res["training stage mean"]
            if len(va):
                scores={k:avg(((p[va]-actual[va])**2).mean(1),gr[va]) for k,p in pp.items()}
                k=min(scores,key=scores.get)
                for kk,v in scores.items():gather.append((f,kk,v/max(1e-10,scores["common"])))
            else:k=external_cfg[f]
            opt[f]=k;res[f]=pp[k]
        cfgs[str(h0)]=opt
        swap_loss=[]
        for ii in te:
            peer=te[(gr[te]==gr[ii])&(te!=ii)]
            if len(peer):
                # Swap only first-leg change in conditional age; keep both target macro fractions and origin identity.
                aa=shrink_to_simplex(source_age[ii]+inside[peer]-source_age[peer])
                qq=cont(aa,np.full(len(peer),ii))
                ll=((qq-actual[ii])**2).mean(1)
                errors["all legal swapped age updates"][str(gr[ii])].append(float(np.mean(ll)));swap_loss.append(len(peer))
        tag=str(h0);ranks[tag]=dict(max_composition_error=float(abs(own-directage).max()),swapped_pairs=sum(swap_loss))
        for k,p in res.items():
            loss=((p[te]-actual[te])**2).mean(1)
            for g,val in zip(gr[te],loss):errors[k][str(g)].append(float(val))
            pred[tag+"/"+k]=p[te]
        pred.update({tag+"/truth":actual[te],tag+"/group":gr[te],tag+"/data_rows":rows[te],
                     tag+"/middle_age":m[te],tag+"/origin_micro":view[te]})
    for k,v in (("residence",age),("ordinary",markov),("free",free)):pred["Q/"+k]=v["matrix"]
    np.savez_compressed("residence-"+panel+"-"+str(fold)+".npz",**pred)
    return errors,{"observer":meta,"windows":ranks,"config":cfgs},gather


def measures(error):
    return {k:{"rmse":float(np.mean([np.mean(v) for v in gg.values()])**.5),
               "culture_rmse":{g:float(np.mean(v)**.5) for g,v in gg.items()}} for k,gg in error.items()}


def main():
    import sys
    out={};selection=defaultdict(lambda:defaultdict(list))
    for panel in ("Cuomo","Jerber"):
        d,cells,y=observed_bags(panel)
        err,meta,records=run_panel(panel,d,cells,y,"formal")
        out[panel]={"scores":measures(err),"fits":meta}
        for f,k,v in records:selection[f][k].append(v)
        print(panel,{k:round(q["rmse"],5) for k,q in out[panel]["scores"].items()},flush=True)
    ex={f:min(qq,key=lambda k:np.mean(qq[k])) for f,qq in selection.items()}
    if "--formal" in sys.argv:
        Path("residence-formal.json").write_text(json.dumps(out,indent=2))
        print("formal configs",ex)
        return
    reporter="markers" if "--markers" in sys.argv else "author"
    if reporter=="author" and not Path("CD34-author-classes.npz").exists():
        raise FileNotFoundError("CD34 author labels must be matched to the 12 source bags")
    errors=defaultdict(dict);meta={}
    for donor in (13176,27678,31800,32606):
        d,cells,y=external(donor,reporter=reporter);err,m,_=run_panel("CD34",d,cells,y,str(donor)+(("-markers") if reporter=="markers" else ""),ex)
        for k,v in err.items():errors[k].update(v)
        meta[str(donor)]=m
    out["CD34"]={"scores":measures(errors),"fits":meta,"external_cfg":ex}
    print("CD34",{k:round(q["rmse"],5) for k,q in out["CD34"]["scores"].items()},flush=True)
    Path("residence"+("-markers" if reporter=="markers" else "")+".json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":main()
