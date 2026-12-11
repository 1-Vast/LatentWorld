"""Confirm the fixed phase model against direct shrinkage on an additional RNA-seq cohort."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from study import queries, ridge, harmonic, group_weight, rotate, score, baseline_features, CLOCK, DIRECT


def calc(panel, frozen, original, out):
    with np.load(panel) as f: d={k:f[k] for k in f}
    cfg=json.loads(frozen.read_text())
    prior=json.loads(original.read_text())
    X=d["rna"].astype(float); ids=d["ids"]
    trstudy=d["study"]=="TrTe"
    hsh=lambda s:hashlib.sha256(s.encode()).digest()
    u=sorted(set(ids[trstudy]),key=lambda g:hsh("time10-circ/"+g))
    dev=trstudy & np.isin(ids,u[::5]); tr=trstudy & ~dev
    timed=tr & np.isfinite(d["phase"])
    times=harmonic(d["phase"]); cols=np.flatnonzero(np.isfinite(X[tr]).all(0))
    A=X[timed][:,cols].copy(); T=times[timed].copy()
    for g in np.unique(ids[timed]):
        mask=ids[timed]==g
        A[mask]-=A[mask].mean(0)
        T[mask]-=T[mask].mean(0)
    rank=np.sum((T@np.linalg.lstsq(T,A,rcond=None)[0])**2,axis=0)/np.maximum(1e-12,np.sum(A**2,axis=0))
    genes=cols[np.argsort(-rank,kind="stable")[:128]]
    clockdata=X[:,genes]; mu=clockdata[tr].mean(0)
    clockdata=(np.where(np.isfinite(clockdata),clockdata,mu)-mu)/np.maximum(clockdata[tr].std(0),.015)
    dv=queries(d,dev,2); ab=queries(d,tr,1); ab2=queries(d,tr,2)
    panels={"hash64":sorted(cols,key=lambda j:hsh("time10-target/"+d["genes"][j]))[:64],"rhythmic64":genes[:64]}
    choices=[(half,beta,mix) for half in (0.,4.,12.,48.,1e9) for beta in (0.,.5,1.) for mix in (0.,.5,1.)]
    safe={}; functions={}; archive={}
    for name,cc in panels.items():
        y=X[:,cc]; base=group_weight(ids[tr])@y[tr]
        x=np.where(np.isfinite(y),y,base)
        ref=ridge(times[timed],y[timed],ids[timed],1e-7)
        wi,wj=divmod(cfg[name]["index"]["world"],3)
        di,dj=divmod(cfg[name]["index"]["direct"],3)
        def clock(k):
            v=ridge(clockdata[timed],times[timed],ids[timed],CLOCK[k])(clockdata)
            return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-10)
        q=clock(wi); qd=clock(di)
        i,j,h,i2=ab
        retention={}
        for beta in (0.,.5,1.):
            residue=x-(base+beta*(ref(q)-base))
            w=group_weight(ids[i])
            cov=w@(residue[i]*residue[j])
            rho=cov/np.maximum(w@residue[i]**2,1e-10)
            retention[beta]=np.clip(rho,.01,.9999)
        fa,fb,fh,fh2=(np.concatenate(v) for v in zip(ab,ab2))
        directfit=ridge(baseline_features(x[fa],qd[fa],fh+fh2),y[fb]-x[fa],ids[fa],DIRECT[dj])
        def apply(i,dt,qsrc,setting,ref=ref,x=x,base=base,retention=retention):
            half,beta,mix=setting
            decay=np.exp2(-dt[:,None]/half) if half>0 else np.zeros((len(i),1))
            decay=(1-mix)*decay+mix*retention[beta][None,:]**(dt[:,None]/3.)
            r0=base+beta*(ref(qsrc)-base)
            r1=base+beta*(ref(rotate(qsrc,dt))-base)
            return r1+decay*(x[i]-r0)
        a,b,h,k=dv
        vals=np.array([score(y[b],apply(a,h+k,q[a],sett),ids[a])[0] for sett in choices])
        nop=[j for j,set_ in enumerate(choices) if set_[1]==0.]
        best=int(np.argmin(vals)); bg=nop[np.argmin(vals[nop])]
        worldset=((4.,12.,48.)[wj],1.,0.)
        assert np.isclose(vals[choices.index(worldset)],cfg[name]["grid"]["world"][wi*3+wj])
        safe[name]={"settings":choices,"dev":vals.tolist(),"direct_choice":choices[best],"no_phase_choice":choices[bg],"world":worldset}
        functions[name]=(apply,worldset,choices[best],choices[bg],x,y,q,qd,directfit)
    out.mkdir(parents=True,exist_ok=True)
    (out/"strong-frozen.json").write_text(json.dumps(safe,indent=2,allow_nan=False))
    res={}
    for cohort in ("V1","V3"):
        if cohort=="V1":
            a,b,h,k=queries(d,d["study"]=="V1",2)
        else:
            aa=[];bb=[];hh=[];kk=[]
            for g in sorted(set(ids[d["study"]=="V3"])):
                ix=sorted(np.flatnonzero(ids==g),key=lambda i:int(d["accession"][i].split("_X")[-1][:-2]))
                hh_raw=np.diff(d["local"][ix])%24
                for n in range(len(ix)-2):
                    if np.all(np.abs(hh_raw[n:n+2]-2)<=.75):
                        aa.append(ix[n]);bb.append(ix[n+2]);hh.append(hh_raw[n]);kk.append(hh_raw[n+1])
            a,b,h,k=map(np.array,(aa,bb,hh,kk))
        dt=h+k
        assert not set(ids[a]) & set(ids[tr|dev])
        for name,(apply,worldset,bs,ns,x,y,q,qd,directfit) in functions.items():
            world=apply(a,dt,q[a],worldset)
            direct=x[a]+directfit(baseline_features(x[a],qd[a],dt))
            preds=dict(world=world,direct=direct,strong_direct=apply(a,dt,q[a],bs),shrunk_origin=apply(a,dt,q[a],ns),persistence=x[a])
            held=ids[a]
            per={key:score(y[b],val,held) for key,val in preds.items()}
            valid=np.isfinite(d["phase"][a])
            estimated=(np.arctan2(q[a,1],q[a,0])*12/np.pi)%24
            terr=np.abs((estimated[valid]-d["phase"][a[valid]]+12)%24-12)
            # Replace the phase only. Keep each recipient's origin RNA and hours.
            wrong=[]
            for j,i in enumerate(a):
                others=np.flatnonzero(held!=held[j])
                alt=apply(np.full(len(others),i),np.full(len(others),dt[j]),q[a[others]],worldset)
                wrong.append(float(np.sqrt(np.nanmean((alt-y[b[j]])**2,axis=1)).mean()))
            macro={key:v[0] for key,v in per.items()}
            macro["wrong_phase"]=float(np.mean([np.mean(np.array(wrong)[held==g]) for g in sorted(set(held))]))
            bootstrap={}
            for key in ("strong_direct","shrunk_origin","direct"):
                dif=np.array([per["world"][1][g]-per[key][1][g] for g in sorted(per["world"][1])])
                rng=np.random.default_rng(662)
                ci=np.quantile(dif[rng.integers(len(dif),size=(5000,len(dif)))].mean(1),[.025,.975])
                bootstrap[key]=dict(delta=float(dif.mean()),wins=int((dif < -1e-12).sum()),ci95=ci.tolist())
            if cohort=="V1":
                for m in ("world","direct","persistence"): np.testing.assert_allclose(macro[m],prior[name]["scores"][m],atol=1e-12)
            oracle=apply(a[valid],dt[valid],times[a[valid]],worldset)
            result=dict(macro=macro,paired=bootstrap,phase_mae=score(terr[:,None],np.zeros((len(terr),1)),held[valid])[0],
                        oracle=score(y[b][valid],oracle,held[valid])[0],world_on_oracle_subset=score(y[b][valid],world[valid],held[valid])[0],
                        n=len(held),subjects=len(set(held)),phase_labels=int(valid.sum()),min_gene_support=int(np.isfinite(y[b]).sum(1).min()))
            res.setdefault(cohort,{})[name]=result
            archive[cohort+"_"+name]=dict(group=held,target=y[b],source_row=a,target_row=b,hours=dt,wrong=np.array(wrong),**preds)
    for tag,arr in archive.items(): np.savez_compressed(out/(tag+".npz"),**arr)
    (out/"strong-scores.json").write_text(json.dumps(res,indent=2,allow_nan=False))
    print({k:{n:s["macro"] for n,s in v.items()} for k,v in res.items()})


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("panel","frozen","original","out"): ap.add_argument("--"+key,type=Path,required=True)
    c=ap.parse_args()
    calc(c.panel,c.frozen,c.original,c.out)
