"""Independently audit FIR and week-three observation exchange on the archived RNA counts."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm


CAL=("acute","W1","C2","I2","C3","I3")
NODES=("W1","C2","I2","C3","I3","C4","I4")


def check(a,b):
    np.testing.assert_allclose(a,b,rtol=2e-7,atol=2e-9,equal_nan=False)


def mean2(x):
    return float(np.mean(x*x))


def fir(d,folder):
    y,lib,idx,unique=d
    rows=[]; axes={}
    for axis in ("f0","broad"):
        for r in (1,2,3):
            with np.load(folder/f"{axis}_rep{r}.npz",allow_pickle=False) as a:
                g=a["score"]
                cal=np.array([[idx[c,t] for t in (1,2,3) if t!=r] for c in CAL])
                np.testing.assert_array_equal(cal,a["train_rows"])
                if axis=="broad":
                    eligible=unique & (np.expm1(y[cal[:4].ravel()]).mean(0)>=1.)
                    np.testing.assert_array_equal(np.flatnonzero(eligible),g)
                elif axis not in axes:
                    axes[axis]=g
                else:
                    np.testing.assert_array_equal(axes[axis],g)
                x=np.array([.5*(y[i,g]+y[j,g]) for i,j in cal]);check(x,a["train_means"])
                acute,w,c2,i2,c3,i3=x;k0,k1=c2-i2,c3-i3
                beta=np.linalg.lstsq(k0[:,None],k1,rcond=None)[0].item() if k0@k0>0 else 0.
                check(k0,a["k0"]);check(k1,a["k1"]);check(beta,a["beta"])
                truth={c:y[idx[c,r],g] for c in NODES if (c,r) in idx}
                for c,v in truth.items():
                    check(v,a["truth_"+c])
                for tail,k2 in (("zero",0*k1),("carry",k1),("signed_projection",beta*k1)):
                    check(k2,a["k2_"+tail])
                    for anchor,c4 in (("hold_C3",c3),("latest_ON",2*c3-c2)):
                        for carry,h in (("template",0.),("own_acute",y[idx["acute",r],g]-acute)):
                            method=f"{tail}_{anchor}_{carry}"
                            trajectory=np.stack((w,c2,c2-k0,c3,c3-k1,c4,c4-k0-k2))+h
                            check(trajectory,a[method])
                            p=dict(zip(NODES,trajectory))
                            for wk in (3,4):
                                for arm in "CI":
                                    end=arm+str(wk);prev=arm+str(wk-1)
                                    if end not in truth:
                                        continue
                                    for metric,e in (("endpoint",p[end]-truth[end]),
                                          ("change_from_W1",(p[end]-p["W1"])-(truth[end]-truth["W1"])),
                                          ("change_from_previous",(p[end]-p[prev])-(truth[end]-truth[prev]))):
                                        rows.append((axis,r,wk,arm,metric,method,mean2(e)))
                                c,i="C"+str(wk),"I"+str(wk)
                                if c in truth and i in truth:
                                    rows.append((axis,r,wk,"pair","branch",method,mean2((p[c]-p[i])-(truth[c]-truth[i]))))
    keys=["axis","test_number","week","arm","metric","method"]
    frame=pd.DataFrame(rows,columns=keys+["mse"]);match_rows(frame,folder/"unit_losses.csv",keys)
    per=frame.groupby(["axis","week","metric","method","test_number"]).mse.mean()
    rms=np.sqrt(per.groupby(["axis","week","metric","method"]).mean())
    ref=json.loads((folder/"summary.json").read_text());out={}
    for axis,methods in ref["week4"].items():
        out[axis]={}
        for method,res in methods.items():
            for metric in ("endpoint","change_from_W1","change_from_previous","branch"):
                check(res[metric],rms.loc[(axis,4,metric,method)])
            pair=np.sqrt(per.loc[(axis,4,"branch",method)])
            assert set(pair.index)=={1,2}
            for r,v in pair.items():
                check(v,res["branch_by_number"][str(r)])
            if method.endswith("_hold_C3_template"):
                out[axis][method]=dict(branch_rmse=res["branch"],by_number=res["branch_by_number"])
    return axes["f0"],out,len(rows)


def transition(L,b,h):
    n=len(b);generator=np.zeros((n+1,n+1))
    generator[:n,:n]=L;generator[-1,:n]=b
    T=expm(h*generator)
    return lambda z:z@T[:-1,:-1]+T[-1,:-1]


def ridge_equation(x,y,coef):
    alpha=.1*np.sum(x*x)/x.shape[1]+1e-8
    check(x.T@(y-x@coef),alpha*coef)


def match_rows(df,path,keys):
    a=df.set_index(keys).mse.sort_index();b=pd.read_csv(path).set_index(keys).mse.sort_index()
    pd.testing.assert_index_equal(a.index,b.index);check(a,b)


def updates(d,folder,wm):
    y,lib,idx,unique=d;rows=[]
    for held in combinations((1,2,3),2):
        t=(set((1,2,3))-set(held)).pop()
        cal=[idx[c,t] for c in CAL]
        for axis in ("wm64","broad"):
            with np.load(folder/f"{axis}_train{t}.npz",allow_pickle=False) as arc:
                a=dict(arc)
            np.testing.assert_array_equal(cal,a["train_rows"]);np.testing.assert_array_equal(held,a["held"])
            g,m=a["targets"],a["markers"];assert not np.intersect1d(g,m).size
            if axis=="wm64":
                np.testing.assert_array_equal(g,wm)
            else:
                use=unique&(np.expm1(y[cal[:4]]).mean(0)>=1.);use[m]=False
                np.testing.assert_array_equal(g,np.flatnonzero(use))
            x=y[np.ix_(cal,g)];M=y[np.ix_(cal,m)];D=a["basis"];mu=x[1]
            check(D.T@D,np.eye(3));check(mu,a["mu"])
            z=(x-mu)@D;check(z,a["train_z"])
            start=(y[np.ix_([idx["acute",r] for r in held],g)]-mu)@D
            check(start,a["start"])
            on=transition(a["Lon"],a["bon"],1);off=transition(a["Loff"],a["boff"],1)
            cut=transition(a["Lon"],a["bon"],148/168)(start);check(cut,a["common_cut"])
            open3=np.stack((on(on(cut)),on(off(cut))));check(open3,a["open_s3"])
            mread=a["decoder"];ridge_equation(z,M-M[1],mread)
            for n in sorted(int(k[4:]) for k in a if k.startswith("gain")):
                obs=np.stack([y[np.ix_([idx[arm+"3",r] for r in held],m[:n])] for arm in "CI"])
                gain,dy=a[f"gain{n}"],a[f"direct_gain{n}"]
                ridge_equation(M[:,:n]-M[1,:n],z,gain)
                ridge_equation(M[:,:n]-M[1,:n],x-mu,dy)
                dz=(obs-M[1,:n]-open3@mread[:,:n])@gain
                check(dz,a[f"obs_increment{n}"])
                dm=(obs-M[4:,None,:n])@dy
                swapped=open3.copy()
                for j in (0,1):
                    opposite=1-j
                    swapped[:,j]=start[j]+(open3[:,opposite]-start[opposite])
                states={"open":open3,"pred_swap":swapped,"own":open3+dz,"obs_swap":open3+dz[:,[1,0]]}
                for mode,state in states.items():
                    f3=mu+state@D.T;f4=mu+np.stack((on(state[0]),off(state[1])))@D.T
                    preds={"flow":(f3,f4)}
                    if mode!="pred_swap":
                        b3=np.repeat(x[4:,None],2,axis=1)
                        b4=b3+np.stack((x[2]-mu,x[3]-mu))[:,None]
                        shift={"open":0.,"own":dm,"obs_swap":dm[:,[1,0]]}[mode]
                        preds["direct"]=(b3+shift,b4+shift)
                        check((b4+shift)-(b3+shift),b4-b3)
                    for model,(p3,p4) in preds.items():
                        name=f"{model}_{mode}_{n}";check(p3,a[name+"_w3"]);check(p4,a[name+"_w4"])
                        for j,r in enumerate(held):
                            observed={}
                            for l,arm in enumerate("CI"):
                                if (arm+"4",r) not in idx:
                                    continue
                                actual=y[idx[arm+"4",r],g];observed[l]=actual
                                old=y[idx[arm+"3",r],g]
                                for metric,e in (("endpoint",p4[l,j]-actual),
                                        ("change",(p4[l,j]-p3[l,j])-(actual-old))):
                                    rows.append((axis,r,t,arm,n,model,mode,metric,mean2(e)))
                            if len(observed)==2:
                                residual=(p4[0,j]-p4[1,j])-(observed[0]-observed[1])
                                rows.append((axis,r,t,"pair",n,model,mode,"branch",mean2(residual)))
    keys=["axis","label","train","arm","markers","model","mode","metric"]
    frame=pd.DataFrame(rows,columns=keys+["mse"])
    match_rows(frame,folder/"losses.csv",keys)
    match=["axis","markers","model","mode","metric"]
    unit=frame.groupby(match+["label","arm"]).mse.mean().groupby(match+["label"]).mean()
    ref=json.loads((folder/"summary.json").read_text());out={}
    for key,v in unit.groupby(match):
        tag="/".join(map(str,key));rs=ref[tag];check(rs["rmse"],np.sqrt(v.mean()))
        for index,value in v.items():
            check(np.sqrt(value),rs["per_number"][str(index[-1])])
        if key[-1]=="branch":
            out[tag]=rs["rmse"]
    return out,len(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key,path in (("panel","source/weekly.npz"),("fir","fir"),("update","secant_update"),("out","verification_extra.json")):
        p.add_argument("--"+key,type=Path,default=Path(path))
    a=p.parse_args()
    with np.load(a.panel,allow_pickle=False) as arc:
        genes=arc["gene_symbol"];lib=arc["condition"];rep=arc["rep"]
        idx={(c,int(r)):i for i,(c,r) in enumerate(zip(lib,rep))};assert len(idx)==29
        counts=arc["counts"];den=counts.sum(1)
        y=np.log1p(counts*(1e6/den[:,None]));check(y,arc["log_cpm"])
        names=[s.strip() for s in genes];number=Counter(names)
        unique=np.array([bool(s) and number[s]==1 for s in names])
    d=y,lib,idx,unique
    panel_hash=sha256(a.panel.read_bytes()).hexdigest()
    assert json.loads((a.fir/"summary.json").read_text())["panel_sha256"]==panel_hash
    wm,fs,nf=fir(d,a.fir);us,nu=updates(d,a.update,wm)
    answer=dict(verified=True,panel_sha256=panel_hash,
                script_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),FIR_loss_rows=nf,update_loss_rows=nu,
                FIR_week4=fs,update_week4_branch=us,
                limits=["W4 C/I pair exists only for numbers 1 and 2. Cross-time culture pairing is undocumented.",
                        "Observation exchange uses a single calibration number and two query numbers; FIR uses two calibration numbers. Broad update scores also exclude measured markers. Cross-program point estimates do not constitute a matched comparison.",
                        "The predicted-displacement permutation keeps the recipient acute state, exchanging the partner's complete acute-to-W3 model increment within each arm. The observed permutation exchanges the latent correction, not the marker values themselves.",
                        "Direct observation correction is added identically to W3 and W4; its W3-to-W4 predicted change is consequently invariant to own versus exchanged corrections.",
                        "The two archives agree on the WM989 target rows; this audit does not reread the independent WM989 source file. It replays frozen fields, validates ridge equations and truth/splits, and does not refit the continuous generators."])
    a.out.write_text(json.dumps(answer,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
