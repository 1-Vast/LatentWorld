"""Exchange only observed week-two innovations, with both queried sample numbers out of training."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from weekly_flow import EARLY, LATE, GAP, fit_field, join_symbols, ridge, space_response


def main(args):
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.panel) as v,np.load(args.source/"fold_0.npz") as source:
        cond=np.array([s.rsplit("_rep_",1)[0] for s in v["title"]])
        rep=v["rep"];score,_,markers,n_a=join_symbols(v["gene_symbol"],source)
        Y=v["log_cpm"][:,score]; M=v["log_cpm"][:,markers]
    records=[]
    for r1,r2 in itertools.combinations((1,2,3),2):
        tr=~np.isin(rep,[r1,r2])&np.isin(cond,EARLY)
        U=np.stack([Y[tr&(cond==p)].mean(0) for p in EARLY])
        mu=U[1]; mm=M[tr&(cond==EARLY[1])].mean(0); D=space_response(U-mu); z=(U-mu)@D
        H=ridge((Y[tr]-mu)@D,M[tr]-mm)
        axis=z[2]-z[3];axis/=np.linalg.norm(axis)
        P=np.outer(axis,axis)
        def row(c,i):
            return np.flatnonzero((cond==c)&(rep==i)).item()
        saved=dict(train_rows=np.where(tr)[0],held=[r1,r2],mu=mu,marker_center=mm,D=D,H=H)
        for tag,parts in (("isotropic",[np.eye(3)]),("future_axis",[P,np.eye(3)-P])):
            push,rates,bias=fit_field(z,parts)
            saved[tag+"_rates"]=rates;saved[tag+"_bias"]=bias
            s2={}
            for n in (n_a,len(markers)):
                gain=ridge((M[tr]-mm)[:,:n],(Y[tr]-mu)@D)
                saved[f"gain{n}"]=gain
                for i in (r1,r2):
                    cut=push((Y[row(EARLY[0],i)]-mu)@D,1,GAP)
                    for j,action in enumerate((1,0)):
                        s=push(cut,action)
                        q=M[row(EARLY[2+j],i),:n]-mm[:n]-(s@H)[:n]
                        s2[i,j]=s,q@gain
                for i,other in ((r1,r2),(r2,r1)):
                    for which in ("open","own","swap"):
                        by_arm={}
                        for j,side in enumerate("CI"):
                            s,own=s2[i,j]
                            if which=="own":s=s+own
                            if which=="swap":s=s+s2[other,j][1]
                            t3=push(s,1)
                            key=f"{tag}_{n}_{i}_{which}_{side}"
                            saved[key+"_cut"]=s
                            for week,state in ((3,t3),(4,push(t3,1-j))):
                                idx=np.flatnonzero((cond==LATE[side+str(week)])&(rep==i))
                                if not len(idx):continue
                                pred=mu+state@D.T;truth=Y[idx.item()]
                                saved[key+f"_w{week}"]=pred
                                by_arm[side,week]=pred-truth
                                err=((state-s)@D.T)-(truth-Y[row(EARLY[2+j],i)])
                                records.append((r1,r2,i,tag,n,which,week,side,"change",np.mean(err**2)))
                        for w in (3,4):
                            if ("C",w) in by_arm:
                                err=by_arm["C",w]-by_arm["I",w]
                                records.append((r1,r2,i,tag,n,which,w,"pair","branch",np.mean(err**2)))
        np.savez_compressed(args.out/f"hold{r1}{r2}.npz",**saved)
    df=pd.DataFrame(records,columns=["held_1","held_2","test","model","markers","update","week","arm","metric","mse"])
    df.to_csv(args.out/"losses.csv",index=False)
    stats={}
    for (m,n,u,w,metric),g in df.groupby(["model","markers","update","week","metric"]):
        units=g.groupby(["test","arm"]).mse.mean().groupby("test").mean()
        stats[f"{m}/{n}/{u}/{w}/{metric}"]=dict(rmse=float(np.sqrt(units.mean())),n=len(units),
                       per_number={str(i):float(np.sqrt(v)) for i,v in units.items()})
    (args.out/"summary.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("panel","source","out"):p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
