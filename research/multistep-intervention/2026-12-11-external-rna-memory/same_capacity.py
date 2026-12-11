"""Replace explicit secant supervision by ordinary affine-flow edge loss at matched capacity."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm
from scipy.optimize import least_squares

from secant_flow import CAL, GAP, STATES


LOG_MIN=np.log(.02)
EDGES=((0,1,GAP),(1,2,1.),(2,4,1.),(3,5,1.))


def phi(k,t):
    return np.expm1(k*t)/k if abs(k)>1e-12 else t+.5*k*t*t


def matrices(par,r0,P,J,t):
    h=par[0]+1j*par[1]
    a=np.exp(t*h); integral=phi(h,t); rest=np.eye(3)-P
    return (a.real*P+a.imag*J+r0**t*rest,
            integral.real*P+integral.imag*J+phi(np.log(r0),t)*rest)


def ordinary(par,r0,P,J,z):
    # Profile the three free ON intercepts, with one vote for each real training edge.
    clock={t:matrices(par,r0,P,J,t) for t in (GAP,1.)}
    X=np.vstack([clock[t][1].T for _,_,t in EDGES])
    y=np.concatenate([z[j]-z[i]@clock[t][0] for i,j,t in EDGES])
    bias=np.linalg.lstsq(X,y,rcond=None)[0]
    return X@bias-y,bias


def edge_fit(r0,P,J,z,positive):
    angle0=0. if positive else -np.pi
    lower=[LOG_MIN,angle0]; upper=[0.,np.pi]
    starts=[(a,b) for a in (-3.,-.3) for b in np.linspace(angle0,np.pi,5)]
    fit=lambda par:ordinary(par,r0,P,J,z)[0]
    results=[least_squares(fit,x,bounds=(lower,upper),ftol=1e-12,xtol=1e-12,gtol=1e-10,
                           max_nfev=200) for x in starts]
    obj=np.array([q.fun@q.fun for q in results])
    if not np.all(np.isfinite(obj)):
        raise ValueError("Non-finite endpoint training objective")
    best=results[int(np.argmin(obj))]
    if not best.success:
        raise RuntimeError(best.message)
    return best.x,obj


def secant(d2,d3,P,J):
    a,b=d2@P,d3@P
    n=np.linalg.norm(a)
    if n<1e-10:
        raise ValueError("Training W2 difference has no component in the fixed plane")
    rho=np.clip(np.linalg.norm(b)/n,.02,1.)
    theta=np.arctan2((d2@J)@b,a@b) if np.linalg.norm(b)>1e-10 else 0.
    return np.array([np.log(rho),theta])


def rollout(cut,on,off):
    c2,i2=on(cut,1.),off(cut,1.)
    c3,i3=on(c2,1.),on(i2,1.)
    return np.stack((cut,c2,i2,c3,i3,on(c3,1.),off(i3,1.)))


def augmented(L,b):
    K=np.zeros((4,4));K[:3,:3]=L;K[3,:3]=b
    times={t:expm(t*K) for t in (GAP,1.,.5)}
    return lambda s,t:(np.r_[s,1.]@times[t])[:3]


def check_archive(path):
    err=0.
    with np.load(path,allow_pickle=False) as f:
        for ref in f["models"]:
            geom=ref.split("__")[0]
            D=f[geom+"_D"]; z=(f["query"]-f["mu"])@D
            on=augmented(f[ref+"_L"],f[ref+"_b"])
            off=augmented(f[ref+"_Loff"],f[ref+"_boff"])
            cut=f[geom+"_matched_W1"] if ref.endswith("matched_W1") else on(z,GAP)
            latent=rollout(cut,on,off)
            for a,b in ((latent,f[ref+"_z"]),(f["mu"]+latent@D.T,f[ref+"_rna"]),
                        (on(on(cut,.5),.5),latent[1]),(off(off(cut,.5),.5),latent[2])):
                err=max(err,float(np.max(abs(a-b))))
                np.testing.assert_allclose(a,b,rtol=2e-9,atol=2e-8)
    return err


def run_fold(f, data, dest, axis, k, held, records):
    condition,rep,expression, symbols=data
    train,score=f["train_rows"],f["score"]
    others=sorted({1,2,3}-{held})
    ix=lambda c,n:np.flatnonzero((condition==c)&(rep==n)).item()
    expected=np.array([[ix(c,n) for n in others] for c in CAL])
    np.testing.assert_array_equal(train,expected)
    np.testing.assert_array_equal(f["phase_labels"],CAL)
    np.testing.assert_array_equal(f["genes"],symbols[score])
    x=expression[np.ix_(train.ravel(),score)].reshape(6,2,-1).mean(1)
    np.testing.assert_allclose(x,f["train_means"])
    query=expression[ix("acute",held),score]
    np.testing.assert_allclose(query,f["acute_query"])
    mu=x[1]; models=[]; diagnostics=[]
    save=dict(train=train,score=score,genes=symbols[score],train_conditions=np.array(CAL),means=x,mu=mu,
              query=query,held=held,states=np.array(STATES),on_edges=np.array(EDGES),off_edge=np.array([1,3,1]))
    for geom,basis,known in (("secant3_plane","secant3",True),("early3_secant_plane","early3",True),
                             ("early3_fixed_plane","early3",False)):
        D=f[basis+"_D"]; r0=float(f[basis+"_early_rho"]); matched=f[basis+"_matched_W1_z"]
        if known:
            P,J=f[basis+"_plane"],f[basis+"_oriented_generator"]
        else:
            # The basis spans only the four through-W2 means. Verify axes (up to signs) without W3.
            _,_,vh=np.linalg.svd(x[:4]-mu,full_matrices=False)
            np.testing.assert_allclose(np.abs(D.T@vh[:3].T),np.eye(3),atol=1e-7)
            P=np.diag([1.,1.,0.]); J=np.array([[0.,1.,0.],[-1.,0.,0.],[0.,0.,0.]])
        np.testing.assert_allclose(J@J,-P,atol=1e-9)
        np.testing.assert_allclose(J.T,-J,atol=1e-9)
        for tag,v in (("D",D),("P",P),("J",J),("r0",r0),("matched_W1",matched)):
            save[geom+"_"+tag]=v
        z=(x-mu)@D; start=(query-mu)@D
        explicit=secant(z[2]-z[3],z[4]-z[5],P,J)
        fits={"explicit":explicit}
        for name,pos in ([("edge_positive",True),("edge_signed",False)] if known else [("edge_signed",False)]):
            fits[name],starts=edge_fit(r0,P,J,z,pos)
            save[geom+"_"+name+"_start_losses"]=starts
        ref_loss=ordinary(explicit,r0,P,J,z)[0]
        ref_ss=float(ref_loss@ref_loss)
        for rule,par in fits.items():
            prefix=geom+"__"+rule
            residual,b=ordinary(par,r0,P,J,z)
            ss=float(residual@residual)
            if rule!="explicit" and ss>ref_ss+1e-7*(1+ref_ss):
                raise ValueError(f"{prefix} edge search failed to match feasible reference")
            L=par[0]*P+par[1]*J+np.log(r0)*(np.eye(3)-P)
            def on(s,t):
                A,F=matrices(par,r0,P,J,t)
                return s@A+b@F
            save[prefix+"_parameters"]=par
            save[prefix+"_edge_residuals"]=residual.reshape(4,3)
            diagnostics.append(dict(geometry=geom,rule=rule,angle=float(par[1]),rho=float(np.exp(par[0])),
                                    edge_ss=ss,explicit_edge_ss=ref_ss))
            for off_kind in ("off_pooled","off_borrow"):
                Loff=np.log(r0)*np.eye(3) if off_kind=="off_pooled" else L
                off_par=[np.log(r0),0.] if off_kind=="off_pooled" else par
                A,F=matrices(off_par,r0,P,J,1.)
                boff=np.linalg.solve(F.T,z[3]-z[1]@A)
                def off(s,t):
                    transition,integral=matrices(off_par,r0,P,J,t)
                    return s@transition+boff@integral
                np.testing.assert_allclose(off(z[1],1.),z[3],atol=1e-8)
                for cut_rule,cut in (("single_flow",on(start,GAP)),("matched_W1",matched)):
                    name=prefix+"__"+off_kind+"__"+cut_rule
                    path=rollout(cut,on,off); rna=mu+path@D.T
                    models.append(name)
                    for tag,val in (("L",L),("b",b),("Loff",Loff),("boff",boff),("z",path),("rna",rna)):
                        save[name+"_"+tag]=val
                    if rule=="explicit" and known:
                        original="_".join((basis,"rotate",off_kind,cut_rule))
                        np.testing.assert_allclose(path,f[original+"_z"],rtol=1e-8,atol=2e-8)
                        for j,node in enumerate(STATES):
                            np.testing.assert_allclose(rna[j],f[original+"_"+node],rtol=1e-8,atol=2e-8)
    # All trajectories have been calculated before reading query W1-W4 observations.
    truth={node:expression[ix(node,held),score] for node in STATES if np.any((condition==node)&(rep==held))}
    for node,v in truth.items():
        np.testing.assert_allclose(v,f["truth_"+node])
        save["truth_"+node]=v
    for name in models:
        pred=dict(zip(STATES,save[name+"_rna"]))
        for w in (3,4):
            for arm in "CI":
                node=arm+str(w); previous=arm+str(w-1)
                if node not in truth:
                    continue
                for metric,e in (("endpoint",pred[node]-truth[node]),
                                 ("change_from_previous",(pred[node]-pred[previous])-(truth[node]-truth[previous])),
                                 ("change_from_W1",(pred[node]-pred["W1"])-(truth[node]-truth["W1"]))):
                    records.append((axis,k,held,w,arm,metric,name,float(e@e/len(e))))
            a,c="C"+str(w),"I"+str(w)
            if a in truth and c in truth:
                e=(pred[a]-pred[c])-(truth[a]-truth[c])
                records.append((axis,k,held,w,"pair","branch",name,float(e@e/len(e))))
    save["models"]=np.array(models)
    np.savez_compressed(dest,**save)
    return dict(axis=axis,source_fold=k,test_number=held,models=len(models),fits=diagnostics,
                max_reopened_replay_error=check_archive(dest))


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    seen=[];records=[]
    with np.load(args.panel,allow_pickle=False) as p:
        data=tuple(p[k] for k in ("condition","rep","log_cpm","gene_symbol"))
    for axis,folder,nfold in (("wm64",args.secant64,5),("broad",args.secant_broad,1)):
        dest=args.out/axis;dest.mkdir(exist_ok=True)
        for k in range(nfold):
            for held in range(1,4):
                file=folder/f"source{k}_rep{held}.npz"
                with np.load(file,allow_pickle=False) as f:
                    diagnostic=run_fold(f,data,dest/file.name,axis,k,held,records)
                diagnostic["source_sha256"]=sha256(file.read_bytes()).hexdigest()
                seen.append(diagnostic)
    df=pd.DataFrame(records,columns=["axis","source_fold","rep","week","arm","metric","model","mse"])
    df.to_csv(args.out/"unit_losses.csv",index=False)
    per=df.groupby(["axis","source_fold","week","metric","model","rep"]).mse.mean()
    np.sqrt(per).rename("rmse").to_csv(args.out/"by_number.csv")
    scores=np.sqrt(per.groupby(["axis","source_fold","week","metric","model"]).mean())
    scores.rename("rmse").to_csv(args.out/"scores.csv")
    w4=scores.reset_index(name="rmse").query("source_fold==0 and week==4")
    paired=per.reset_index(name="mse").query("source_fold==0 and week==4 and metric=='branch'")
    assert set(paired.rep)=={1,2}
    out=dict(script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),diagnostics=seen,
             scope="Equal two plane parameters and three ON and three OFF offsets. Positive and signed angles are distinct search domains. The frozen original planes include calibration W3 contrast. early3_fixed_plane is selected only through W2; edge_signed there sees calibration W3 only as two ordinary labeled ON edges.",
             objective="Each of the four observed ON edges contributes one squared latent endpoint residual. Intercepts are profiled exactly. OFF has one edge and a free offset. Ordinary losses implicitly reflect the two W3 arms, without explicitly fitting a secant.",
             folds="All W4 samples excluded from fit; they were already examined in earlier method design. Half-step composition and original explicit secant paths are numerically replayed. Same matched_W1 is used across fit rules within each geometry.",
             fold0_W4={axis:part.pivot(index="model",columns="metric",values="rmse").to_dict("index")
                       for axis,part in w4.groupby("axis")},
             fold0_W4_branch_by_number={axis:part.assign(rmse=np.sqrt(part.mse)).pivot(index="model",columns="rep",values="rmse").to_dict("index")
                       for axis,part in paired.groupby("axis")})
    (args.out/"summary.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("secant64","secant-broad","panel","out"):
        p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())
