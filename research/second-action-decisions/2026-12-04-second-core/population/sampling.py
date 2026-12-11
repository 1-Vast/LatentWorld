"""Deconvolve sampling variance only at intermediate latent population states."""
import json
from pathlib import Path
import numpy as np
from scipy.linalg import eigh
from forecast import rows_by_origin,kpred,avg
from prepare import DATA


def features(cells,clock,training,pcs,center,scale):
    embeds=[(x-center)/scale@pcs for x in cells]
    landmarks={t:np.quantile(np.vstack([e for e,tt,ok in zip(embeds,clock,training) if ok and tt==t]),[.2,.5,.8],axis=0)
               for t in set(clock)}
    z=[];noise=[]
    for e,t in zip(embeds,clock):
        phi=np.column_stack([e,*[e<q for q in landmarks[t]]])
        z.append(phi.mean(0))
        noise.append(np.cov(phi,rowvar=False)/len(phi))
    return np.array(z),np.array(noise)


def fitlaw(x0,x1,x2,noise,raw,train,test):
    w0,w1,w2=[v[train].mean(0) for v in (x0,x1,x2)]
    sd0,sd1,sd2=[np.maximum(v[train].std(0),.035) for v in (x0,x1,x2)]
    u=(x0-w0)/sd0; m=(x1-w1)/sd1; y=(x2-w2)/sd2
    d=x0.shape[1];eye=np.eye(d);n=len(train)
    S00=u[train].T@u[train]/n; S11=m[train].T@m[train]/n
    S01=u[train].T@m[train]/n; S12=m[train].T@y[train]/n
    S02=u[train].T@y[train]/n
    N=noise[train].mean(0)/sd1[:,None]/sd1[None,:]
    estimates={}
    mids={}
    for lam in (.25,1,4,16):
        inv0=np.linalg.inv(S00+lam*eye)
        h=u[test]@inv0@S01
        e,V=np.linalg.eigh(S11+lam*eye)
        white=(V/e**.5)@V.T
        ee,vv=np.linalg.eigh(white@N@white)
        for theta in (0,.5,1):
            correction=white@(vv/(1-np.clip(theta*ee,0,.85)))@vv.T@white
            second=correction@S12
            key=("sampling corrected" if theta else "ordinary moments",str(lam)+"/"+str(theta))
            estimates[key]=w2+(h@second)*sd2
            mids[key]=(h,second,w2,sd2,w1,sd1,ee)
        estimates["matched direct",str(lam)]=w2+(u[test]@inv0@S02)*sd2
    for k,v in kpred([raw,x0],x2,train,test):
        estimates["full direct",k]=v
    estimates["common","fixed"]=np.broadcast_to(w2,x2[test].shape)
    return estimates,mids


def formal(name):
    d=np.load(name+"-features.npz")
    with np.load(DATA) as f:
        mask=f["source_observed"][np.flatnonzero(f["background_id"]==name)[0]]
        bags={}
        tr=f["trajectory_id"];time=f["source_time_hours"];h=f["elapsed_hours"]
        for side,stamp in (("source",time),("target",time+h)):
            x=f[side+"_x"];valid=f[side+"_valid"];stud=f["background_id"]
            for i in np.flatnonzero(stud==name):
                bags[tr[i],int(stamp[i])]=x[i,valid[i]][:,mask]
    bags=[bags[g,int(t)] for g,t in zip(d["ids"],d["time"])]
    phi,noise=features(bags,d["time"],d["split"]=="train",d["pcs"],d["raw_mean"],d["raw_scale"])
    return d,phi,noise


def evaluate(d,rows,z,noise,train,test):
    a,b,c=rows.T
    results={};aux={}
    for metric,target in [("full RNA",d["mean"][c]),("distribution",z[c])]:
        estimates,mids=fitlaw(z[a],z[b],target,noise[b],d["mean"][a],train,test)
        loss={key:np.mean((v-target[test])**2,axis=1) for key,v in estimates.items()}
        results[metric]=loss
        aux[metric]=estimates,mids,target[test]
    return results,aux


def get_external(hold):
    with np.load("/root/autodl-tmp/lcw_three_tests_20261202a/multiome.npz") as f:
        vocab=np.load(DATA)["feature_names"]
        g,ix,jx=np.intersect1d(vocab,f["gene"],return_indices=True)
        # Archive provided one set of 96 real cells per donor/time; use first 64.
        cube=f["x"][:,:,:64,:][:,:,:,jx]
        donors=np.repeat(f["donor"].astype(str),3)
        t=np.tile(f["days"]*24,4)
        cells=cube.reshape(-1,64,len(g))
        training=donors!=str(hold)
        flat=cells[training].reshape(-1,len(g))
        center=flat.mean(0);scale=np.maximum(flat.std(0),.15)
        a=(flat-center)/scale
        e,v=eigh(a.T@a/len(a),subset_by_index=(len(g)-12,len(g)-1))
        pcs=v[:,::-1]/e[::-1]**.5
        z,noise=features(cells,t,training,pcs,center,scale)
        d=dict(ids=donors,time=t,group=donors,mean=cells.mean(1),days=np.unique(t),genes=g)
        return d,z,noise


def records(data):
    by={}
    for g,vals in data:
        for k,v in vals.items():by.setdefault(k,{}).setdefault(str(g),[]).append(float(v))
    return {k:{"rmse":float(np.mean([np.mean(v) for v in grouped.values()])**.5),
               "culture_rmse":{g:float(np.mean(v)**.5) for g,v in grouped.items()}} for k,grouped in by.items()}


def collect(d,rows,z,idx,choice,aux,rec,store,tag):
    a,b,c=rows.T;groups=d["group"][a[idx]]
    for target,(pred,mids,truth) in aux.items():
        sel={fam:pred[fam,k] for fam,k in choice[target].items()}
        h,second,w2,sd2,w1,sd1,e=mids["sampling corrected",choice[target]["sampling corrected"]]
        sel["measured restart"]=w2+((z[b[idx]]-w1)/sd1@second)*sd2
        # Bypass the population-specific update: retain the standardized initial
        # state, with its new stage reference. Training normalization only.
        tr=np.where(d["split"][a]=="train")[0]
        origin=(z[a[idx]]-z[a[tr]].mean(0))/np.maximum(z[a[tr]].std(0),.035)
        sel["skip"]=w2+(origin@second)*sd2
        delta=h-origin;changed=delta.copy()
        for g in set(groups):
            peers=np.flatnonzero(groups==g)
            if len(peers)>1:changed[peers]=delta[np.roll(peers,1)]
        sel["swap"]=w2+((origin+changed)@second)*sd2
        for i,g in enumerate(groups):
            vals={target+"/"+key:np.mean((v[i]-truth[i])**2) for key,v in sel.items()}
            rec.append((g,vals))
        store.update({tag+"/"+target+"/"+key:v for key,v in {**sel,"true":truth,"groups":groups}.items()})


def main():
    all_cfg={};global_val={};panel_scores={}
    for name in ("Cuomo","Jerber"):
        d,z,noise=formal(name);history=[];full={}
        for days,rows in rows_by_origin(d):
            a,b,c=rows.T; sp=d["split"][a]
            tr,va,te=[np.flatnonzero(sp==s) for s in ("train","val","test")]
            val,_=evaluate(d,rows,z,noise,tr,va)
            cfg={};tag=f"{name}/{days[0]}"
            for metric,comp in val.items():
                w=d["group"][a[va]]
                scores={k:avg(v,w) for k,v in comp.items()}
                cfg[metric]={f:min((k for ff,k in scores if f==ff),key=lambda k:scores[f,k]) for f,k in scores}
                for (family,k),v in scores.items():
                    global_val.setdefault((metric,family),{}).setdefault(k,[]).append(v/scores["common","fixed"])
            all_cfg[tag]=cfg
            _,out=evaluate(d,rows,z,noise,tr,te)
            collect(d,rows,z,te,cfg,out,history,full,tag)
        panel_scores[name]=records(history)
        np.savez_compressed(name+"-sampling.npz",**full)
        print(name,{k:round(v["rmse"],6) for k,v in panel_scores[name].items()},flush=True)
    external={}
    for (metric,fam),grid in global_val.items():
        external.setdefault(metric,{})[fam]=min(grid,key=lambda k:np.mean(grid[k]))
    all_cfg["locked external"]=external
    Path("sampling-selection.json").write_text(json.dumps(all_cfg,indent=2))
    rec=[];out={}
    for j in (13176,27678,31800,32606):
        d,z,noise=get_external(j)
        d["split"]=np.where(d["group"]!=str(j),"train","test")
        days,rows=next(rows_by_origin(d));a=rows[:,0]
        tr=np.where(d["split"][a]=="train")[0];te=np.where(d["split"][a]=="test")[0]
        _,aux=evaluate(d,rows,z,noise,tr,te)
        collect(d,rows,z,te,external,aux,rec,out,str(j))
    panel_scores["CD34"]=records(rec)
    np.savez_compressed("CD34-sampling.npz",**out)
    print("CD34",{k:round(v["rmse"],6) for k,v in panel_scores["CD34"].items()},flush=True)
    Path("sampling.json").write_text(json.dumps(panel_scores,indent=2))

if __name__=="__main__":
    main()
