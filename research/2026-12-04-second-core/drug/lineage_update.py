"""Exact prequential evaluation of a finite clone-composition mixture, conditional on observed sisters."""
from pathlib import Path
import json,sys
import numpy as np
sys.path.append("/root/autodl-tmp/lcw_nested_lineage.ON2f0ui3")
from native_lineage import CloneFateReference

base=Path("/root/autodl-tmp/lcw_second_dynamics.iSPvq3sb/pair")


def evaluate():
    counts=np.load(base/"umbilical.npz")["y"].astype(int)
    report={};detailed={};err=0.
    for name in ("DMSO-A","DMSO-B","UM171-A","UM171-B"):
        f=np.load(base/(name+"-forecast.npz"));tr,te=f["train"],f["test"]
        p=f["marginal fixed/own/p"];ref=CloneFateReference.fit(counts[tr])
        for depth in (1,2):
            out={};units=[]
            for k,n in enumerate(counts[te]):
                if n.sum()<=depth:continue
                pi=p[k]/p[k].sum();st=ref.condition(pi)
                obs=counts[te[(k+1)%len(te)]]; obs=obs/obs.sum()
                marg=st.marginal()
                err=max(err,float(np.max(np.abs(marg-pi))))
                scores={}
                def record(key,q,yy,wt):
                    scores[key]=scores.get(key,0.)-wt*np.dot(yy,np.log(np.maximum(q,1e-15)))
                for i in np.flatnonzero(n):
                    one=np.zeros(len(n));one[i]=1
                    pr1=n[i]/n.sum();r1=n-one
                    steps=[(one,pr1,r1)] if depth==1 else []
                    if depth==2:
                        for j in np.flatnonzero(r1):
                            ns=one.copy();ns[j]+=1
                            steps.append((ns,pr1*r1[j]/r1.sum(),n-ns))
                    for ns,weight,r in steps:
                        yy=r/r.sum()
                        w=st.weights*np.prod(st.components[:,ns>0]**ns[ns>0],axis=1)
                        own=(w@st.components)/w.sum()
                        record("same clone",own,yy,weight)
                        record("no observation",pi,yy,weight)
                        for a in (.03,.1,.3,1.,3.,10.,30.,100.):
                            record("Dirichlet "+str(a),(a*pi+ns)/(a+depth),yy,weight)
                # Score each possible foreign observation before averaging its loss.
                score=0.;kn=counts[te[(k+1)%len(te)]]
                if kn.sum()>=depth:
                    for i in np.flatnonzero(kn):
                        ww=st.weights*st.components[:,i];rr=kn.copy();rr[i]-=1
                        if depth==1:
                            q=ww@st.components/ww.sum()
                            score-=obs[i]*np.dot(n/n.sum(),np.log(q.clip(1e-15)))
                        else:
                            for j in np.flatnonzero(rr):
                                w=ww*st.components[:,j];q=w@st.components/w.sum()
                                score-=obs[i]*rr[j]/rr.sum()*np.dot(n/n.sum(),np.log(q.clip(1e-15)))
                    scores["wrong clone"]=score
                for key,val in scores.items():out.setdefault(key,[]).append(val)
                units.append(te[k])
            avg={k:np.mean(v) for k,v in out.items()}
            best=min((k for k in avg if k.startswith("Dirichlet")),key=avg.get)
            report[name+"/"+str(depth)]={"clones":len(units),"NLL":{k:float(avg[k]) for k in ("same clone","no observation","wrong clone",best)}}
            for k,v in out.items():detailed[f"{name}/{depth}/{k}"]=v
            detailed[f"{name}/{depth}/index"]=units
    report["max_marginal_error"]=err
    Path("lineage-update.json").write_text(json.dumps(report,indent=2));np.savez_compressed("lineage-update-pred.npz",**detailed)
    print(report,flush=True)


if __name__=="__main__":evaluate()
