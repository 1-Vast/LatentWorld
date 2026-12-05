"""Composition over a held duration, with individually scored midpoint ablations."""
from collections import defaultdict
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

TASK={"Cuomo":(0,24,48),"heart":(24,72,120),"tcell":(2,12,48)}
DEVELOP={"Cuomo":[(0,24),(24,48),(48,72),(0,72)],"heart":[(0,48),(48,120),(24,96),(0,144)],
         "tcell":[(0,12),(8,48),(24,72),(4,24)]}

def rotate(x,a,b,k):
    dot=float(np.clip(a@b,-1,1))
    ort=b-dot*a; sn=np.linalg.norm(ort)
    if sn<1e-10:return x.copy()
    ort/=sn
    ang=k*np.arctan2(sn,dot);c=np.cos(ang);s=np.sin(ang)
    i=x@a;j=x@ort
    return x+((c-1)*i-s*j)[:,None]*a+(s*i+(c-1)*j)[:,None]*ort


class Reference:
    def __init__(self,d,train,held):
        self.d=d; self.tr=train; self.held=held
        self.t=d["times"].astype(float); self.span=self.t[-1]-self.t[0]
        ds=d["don"][train];x=d["data"][train];mask=np.isfinite(x[:,:,0])
        self.mu=np.stack([np.mean([x[(ds==u)&mask[:,j],j].mean(0) for u in np.unique(ds[mask[:,j]])],axis=0)
                          for j in range(len(self.t))])
        vel=np.gradient(self.mu,self.t,axis=0)
        self.u=vel/np.linalg.norm(vel,axis=1,keepdims=True).clip(1e-12)
        self.r=x-self.mu;self.mask=mask
        self.allowed=[(i,j) for j in range(len(self.t)) for i in range(j)
                      if abs(self.t[j]-self.t[i]-held)>1e-7 and (mask[:,i]&mask[:,j]).sum()>=2]
        self.fit={}

    def regress(self,x,i,j,key):
        mode,lam,prior=key
        kk=i,j,mode,lam,prior
        if kk not in self.fit:
            ok=self.mask[:,i]&self.mask[:,j]
            a,b=self.r[ok,i],self.r[ok,j]
            y=b-prior*a
            if mode=="diagonal":
                gv=np.mean(a*a,axis=0)
                val=(a*y).mean(0)/(gv+lam*max(gv.mean(),1e-8))
                self.fit[kk]=(None,val)
            else:
                raw=a@a.T
                radius=max(np.mean(np.diag(raw)),1e-8)
                coef=np.linalg.solve(raw+lam*radius*np.eye(len(a)),y)
                self.fit[kk]=(a,coef)
        a,c=self.fit[kk]
        return prior*x+(x*c if a is None else (x@a.T)@c)

    def trans(self,r,i,j,k,rate,mode):
        decay=np.exp(-rate*(self.t[j]-self.t[i])/self.span)
        if mode=="path":
            for step in range(i,j):r=rotate(r,self.u[step],self.u[step+1],k)
        elif mode=="end":r=rotate(r,self.u[i],self.u[j],k)
        elif mode=="reference":
            r=rotate(rotate(r,self.u[i],self.u[0],k),self.u[0],self.u[j],k)
        return decay*r

    def through_identity(self,q,i,j,head):
        # Hide both query stages from the donor identity and exclude every
        # anchor that would itself form one of the registered held durations.
        anchors=[s for s in range(len(self.t)) if s not in (i,j) and
                 all(abs(abs(self.t[s]-self.t[u])-self.held)>1e-7 for u in (i,j))]
        if not anchors:
            return q
        mask=self.mask[:,anchors]
        den=mask.sum(1)
        identity=np.nansum(self.r[:,anchors],axis=1)/np.maximum(den,1)[:,None]
        def learn(a,b,test,ok):
            a=a[ok];b=b[ok]
            if not len(a):return test
            mode,lam,prior=head
            if mode=="diagonal":
                v=(a*a).mean(0)
                return prior*test+test*((a*(b-prior*a)).mean(0)/(v+lam*max(v.mean(),1e-8)))
            gram=a@a.T
            return prior*test+test@a.T@np.linalg.solve(gram+lam*max(gram.diagonal().mean(),1e-8)*np.eye(len(a)),b-prior*a)
        estimated=learn(self.r[:,i],identity,q,(den>0)&self.mask[:,i])
        return learn(identity,self.r[:,j],estimated,(den>0)&self.mask[:,j])

    def predictions(self,q,i,j,only=None):
        def take(f,k):return only is None or only.get(f)==k
        x=q-self.mu[i]
        for mode in ("path","end","reference","no rotation"):
            for k in ((0.,) if mode=="no rotation" else (0.,.5,1.)):
                for rate in (0.,.5,2.,5.):
                    key=f"{k}/{rate}"
                    if take(mode,key):
                        yield mode,key,self.mu[j]+self.trans(x,i,j,k,rate,mode)
        if take("forced full rotation","1/0"):
            yield "forced full rotation","1/0",self.mu[j]+self.trans(x,i,j,1.,0.,"path")
        if take("population mean","zero"):
            yield "population mean","zero",np.repeat(self.mu[j][None],len(q),axis=0)
        target=self.t[j]-self.t[i]
        train_pairs=[z for z in self.allowed if z!=(i,j)]
        dist=lambda p:(self.t[p[0]]-self.t[i])**2+(self.t[p[1]]-self.t[j])**2+(self.t[p[1]]-self.t[p[0]]-target)**2
        near=sorted(train_pairs,key=dist)
        for mode in ("diagonal","ridge"):
            for lam in (.1,3.):
                for prior in (0.,.5,1.):
                    key=f"{mode}/{lam}/{prior}"
                    head=(mode,lam,prior)
                    if take("same schedule direct",key):
                        yield "same schedule direct",key,self.mu[j]+self.regress(x,i,j,head)
                    if take("static donor plus stage",key):
                        yield "static donor plus stage",key,self.mu[j]+self.through_identity(x,i,j,head)
                    if take("ordinary adjacent",key):
                        z=x
                        for l in range(i,j):
                            if (l,l+1) in self.allowed:z=self.regress(z,l,l+1,head)
                        yield "ordinary adjacent",key,self.mu[j]+z
                    for count in (1,3):
                        tag=key+"/"+str(count)
                        if take("other schedule direct",tag):
                            ww=np.array([1/max(dist(r),1.) for r in near[:count]])
                            ww/=ww.sum()
                            z=sum(w*self.regress(x,*p,head) for w,p in zip(ww,near[:count]))
                            yield "other schedule direct",tag,self.mu[j]+z


def fold_groups(groups):
    uniq=sorted(set(groups),key=lambda u:hashlib.sha256(("curve-held/"+u).encode()).digest())
    return np.array([uniq.index(g)%4 for g in groups])


def main(name):
    d=dict(np.load(name+".npz"))
    x,t,gr,don,role=[d[k] for k in ["data","times","groups","don","roles"]]
    present=np.isfinite(x[:,:,0]); ix=np.arange(len(x));i,m,j=[list(t).index(v) for v in TASK[name]]
    horizon=t[j]-t[i]
    dev=[(list(t).index(a),list(t).index(b)) for a,b in DEVELOP[name]]
    assert all(t[y]-t[x]!=horizon for x,y in dev)
    if name=="Cuomo":
        tr=ix[role=="train"];val=ix[role=="val"];te=ix[role=="test"]
        outer=[(tr,te,[(tr,val)])]
    else:
        outer=[];fold=fold_groups(don)
        for f in np.unique(fold):
            tr=ix[(fold!=f)&(role=="A")]
            test=ix[fold==f]
            inner=[(tr[fold[tr]!=h],tr[fold[tr]==h]) for h in np.unique(fold[tr])]
            outer.append((tr,test,inner))
    families=defaultdict(list); selected=[];val_lens=[];records=[];swap_indices=[];mid_rec=[];tang=[];repeat=[]
    for tr,te,inner in outer:
        scores=defaultdict(list)
        for tt,vv in inner:
            ref=Reference(d,tt,horizon)
            for a,b in dev:
                v=vv[present[vv,a]&present[vv,b]]
                if not len(v):continue
                for fam,key,res in ref.predictions(x[v,a],a,b):
                    err=np.sqrt(((res-x[v,b])**2).mean(1))
                    scores[fam,key].extend(np.mean(err[gr[v]==g]) for g in np.unique(gr[v]))
        best={fam:min((key for f,key in scores if f==fam),key=lambda k:np.mean(scores[fam,k])) for fam,_ in scores}
        val_lens.append(len(scores));selected.append(best)
        ref=Reference(d,tr,horizon)
        te=te[present[te,i]&present[te,m]&present[te,j]]
        if not len(te):continue
        assert set(don[tr]).isdisjoint(don[te])
        for fam,key,pred in ref.predictions(x[te,i],i,j,best):families[fam].extend(pred)
        k,rate=map(float,best["path"].split("/"))
        src=x[te,i]-ref.mu[i];mid=ref.trans(src,i,m,k,rate,"path")
        base=ref.trans(src,i,m,0.,rate,"no rotation")
        stop=ref.mu[j]+ref.trans(base,m,j,k,rate,"path")
        own=ref.mu[j]+ref.trans(mid,m,j,k,rate,"path")
        families["skip first reorientation"].extend(stop)
        families["measured restart"].extend(ref.mu[j]+ref.trans(x[te,m]-ref.mu[m],m,j,k,rate,"path"))
        families["forced nonrotating identity"].extend(ref.mu[j]+src)
        families["forced full end-only"].extend(ref.mu[j]+ref.trans(src,i,j,1.,0.,"end"))
        families["matched strength end-only"].extend(ref.mu[j]+ref.trans(src,i,j,k,rate,"end"))
        families["matched strength no rotation"].extend(ref.mu[j]+ref.trans(src,i,j,k,rate,"no rotation"))
        assert np.max(np.abs(own-np.array(families["path"][-len(te):])))<1e-9
        changed=own-stop;records.extend(te)
        delta=[]
        for n,idx in enumerate(te):
            same=(gr[te]==gr[idx]) if name=="Cuomo" else (role[te]==role[idx])
            ss=np.where((don[te]!=don[idx])&same)[0]
            # Every admissible held source is scored individually. No averaging of predictions.
            dv=[np.sqrt(np.mean((stop[n]+changed[q]-x[idx,j])**2)) for q in ss]
            delta.append(float(np.mean(dv)) if dv else np.nan)
        mid_rec.extend(delta)
        tang.append({"turn_degrees":np.degrees(np.arccos((ref.u[:-1]*ref.u[1:]).sum(1).clip(-1,1))).tolist(),
                     "difference_full_route_vs_end":float(np.sqrt(np.mean((ref.trans(src,i,j,1.,0.,"path")-ref.trans(src,i,j,1.,0.,"end"))**2)))})
    idx=np.array(records)
    yy=x[idx,j]
    primary=role[idx]!="B"
    ms={k:np.sqrt(np.mean((np.array(z)-yy)**2,axis=1)) for k,z in families.items()}
    ms["single swapped first reorientation"]=np.array(mid_rec)
    ugs=np.unique(gr[idx][primary])
    def aggr(z,mask):
        keep=mask & np.isfinite(z)
        return float(np.mean([z[keep&(gr[idx]==g)].mean() for g in np.unique(gr[idx][keep])])) if keep.any() else None
    summary={k:aggr(z,primary) for k,z in ms.items()}
    donor_wins={};rng=np.random.default_rng(4351)
    for k,z in ms.items():
        keep=primary&np.isfinite(z)
        groups=np.unique(gr[idx][keep])
        if not len(groups):continue
        diff=np.array([np.mean((ms["path"]-z)[keep&(gr[idx]==u)]) for u in groups])
        bs=rng.integers(len(groups),size=(10000,len(groups)))
        donor_wins[k]={"win":int((diff < -1e-12).sum()),"n":len(groups),"delta":float(diff.mean()),
                       "paired95":np.quantile(diff[bs].mean(1),[.025,.975]).tolist()}
    for target in np.unique(don[idx][~primary]):
        both=np.where(don[idx]==target)[0]
        if len(both)!=2:continue
        a,b=both
        if role[idx[a]]=="B":a,b=b,a
        repeat.append({"donor":target,"endpoint_repA_minus_repB_RMSE":float(np.sqrt(np.square(yy[a]-yy[b]).mean())),
                       "test_A":{k:float(v[a]) for k,v in ms.items() if np.isfinite(v[a])},
                       "test_B":{k:float(v[b]) for k,v in ms.items() if np.isfinite(v[b])}})
    out={"study":name,"times":t.tolist(),"heldout_schedule":TASK[name],"heldout_duration":int(horizon),
         "primary_n":int(primary.sum()),"primary_groups":len(ugs),"features":len(d["genes"]),"outer_configs":selected,
         "primary_RMSE":summary,"actual_eligible_swaps":int(np.isfinite(ms["single swapped first reorientation"][primary]).sum()),
         "n_extra_repeats":int((~primary).sum()),"calibration_candidates":val_lens,"group_differences":donor_wins,"repeat":repeat,"turn":tang}
    Path(name+"-result.json").write_text(json.dumps(out,indent=2))
    np.savez_compressed(name+"-pred.npz",**{k:np.array(v) for k,v in families.items()},y=yy,idx=idx,groups=gr[idx],role=role[idx],
                        donors=don[idx],swap_rmse=ms["single swapped first reorientation"])
    print(name,len(idx),summary,flush=True)

if __name__=="__main__":
    for name in sys.argv[1:]:main(name)
