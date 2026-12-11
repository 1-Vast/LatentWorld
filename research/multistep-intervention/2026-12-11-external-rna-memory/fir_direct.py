"""Held-number W4 RNA from the action history and a three-tap direct FIR contrast."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


CAL=("acute","W1","C2","I2","C3","I3")
NODES=("W1","C2","I2","C3","I3","C4","I4")
SCHEDULE={"W1":(1,),"C2":(1,1),"I2":(1,0),"C3":(1,1,1),"I3":(1,0,1),
          "C4":(1,1,1,1),"I4":(1,0,1,0)}


def kernel_contrast(plan,kernel):
    # Difference from an all-ON plan at this same week. The initial week is ON in both arms.
    return sum(((1-plan[-lag-1])*tap for lag,tap in enumerate(kernel) if lag<len(plan)),
               start=np.zeros_like(kernel[0]))


def fold(k,axis,d,targets,out,rows):
    cond,rep,genes,y,schedules=d
    train=np.array([[np.flatnonzero((cond==c)&(rep==r)).item() for r in (1,2,3) if r!=k] for c in CAL])
    if axis=="f0":
        cnt=Counter(genes);index={g:i for i,g in enumerate(genes) if cnt[g]==1 and g}
        score=np.array([index[g] for g in targets if g in index],int)
    else:
        names=np.array([str(s).strip() for s in genes]);cnt=Counter(names)
        use=np.array([bool(g) and cnt[g]==1 for g in names])
        score=np.flatnonzero(use&(np.expm1(y[train[:4].flatten()]).mean(0)>=1.))
    assert len(score)>=3 and not np.isin(cond[train],("C4","I4")).any() and not (rep[train]==k).any()
    q0,w,c2,i2,c3,i3=y[np.ix_(train.ravel(),score)].reshape(6,2,-1).mean(1)
    acute_row=np.flatnonzero((cond=="acute")&(rep==k)).item()
    acute_deviation=y[acute_row,score]-q0
    d2,d3=c2-i2,c3-i3
    norm2=float(d2@d2);beta=float((d2@d3)/norm2) if norm2>0 else 0.
    tail={"zero":np.zeros_like(d2),"carry":d3,"signed_projection":beta*d3}
    # Previous direct predictors give the first two branch vectors, with different RNA baselines.
    on2,off2=c2-w,i2-w
    m3=(c3+i3)/2
    np.testing.assert_allclose((m3+on2)-(m3+off2),d2,atol=1e-9)
    np.testing.assert_allclose((c3+on2)-(i3+off2),d2+d3,atol=1e-9)
    store=dict(score=score,genes=genes[score],train_rows=train,train_conditions=np.array(CAL),
               train_numbers=rep[train[0]],test_number=k,acute_row=acute_row,acute_deviation=acute_deviation,
               train_means=np.stack((q0,w,c2,i2,c3,i3)),k0=d2,k1=d3,beta=beta,nodes=np.array(NODES))
    predictions={}
    for kt,k2 in tail.items():
        store["k2_"+kt]=k2
        for anchor,c4 in (("hold_C3",c3),("latest_ON",c3+(c3-c2))):
            byweek=[w,c2,c3,c4]
            for use_start,delta in (("template",np.zeros_like(w)),("own_acute",acute_deviation)):
                model="_".join((kt,anchor,use_start))
                pred={c:byweek[len(SCHEDULE[c])-1]+delta-kernel_contrast(SCHEDULE[c],(d2,d3,k2)) for c in NODES}
                np.testing.assert_allclose(pred["C3"]-pred["I3"],d3,atol=1e-9)
                np.testing.assert_allclose(pred["C4"]-pred["I4"],d2+k2,atol=1e-9)
                predictions[model]=pred
                store[model]=np.stack([pred[c] for c in NODES])
    # Test labels are accessed only after every FIR trajectory has been materialized.
    true={}
    for c,plan in SCHEDULE.items():
        idx=np.flatnonzero((cond==c)&(rep==k))
        if not len(idx):
            continue
        r=idx.item()
        np.testing.assert_array_equal(schedules[r][:len(plan)],plan)
        true[c]=y[r,score]
        store["truth_"+c]=true[c];store["row_"+c]=r
    for name,p in predictions.items():
        for wk in (3,4):
            for arm in ("C","I"):
                c=arm+str(wk)
                if c not in true:
                    continue
                prev=arm+str(wk-1)
                errs={"endpoint":p[c]-true[c],"change_from_previous":(p[c]-p[prev])-(true[c]-true[prev]),
                      "change_from_W1":(p[c]-p["W1"])-(true[c]-true["W1"])}
                for metric,e in errs.items():
                    rows.append((axis,k,wk,arm,metric,name,float(e@e/len(e))))
            c,i="C"+str(wk),"I"+str(wk)
            if c in true and i in true:
                e=(p[c]-p[i])-(true[c]-true[i])
                rows.append((axis,k,wk,"pair","branch",name,float(e@e/len(e))))
    np.savez_compressed(out/f"{axis}_rep{k}.npz",**store)
    return dict(axis=axis,test_number=k,genes=len(score),beta=beta,training_d2_energy=float(norm2/len(score)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("panel","source","out"):
        parser.add_argument("--"+key,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    with np.load(args.panel,allow_pickle=False) as panel:
        data=tuple(panel[k] for k in ("condition","rep","gene_symbol","log_cpm","weekly_actions"))
    src=args.source/"fold_0.npz"
    with np.load(src,allow_pickle=False) as f:
        targets=f["targets"].astype(str)
    records=[];diag=[]
    for axis in ("f0","broad"):
        for k in (1,2,3):
            diag.append(fold(k,axis,data,targets,args.out,records))
    df=pd.DataFrame(records,columns=["axis","test_number","week","arm","metric","method","mse"])
    df.to_csv(args.out/"unit_losses.csv",index=False)
    byrep=df.groupby(["axis","week","metric","method","test_number"]).mse.mean()
    np.sqrt(byrep).rename("rmse").to_csv(args.out/"by_number.csv")
    rms=np.sqrt(byrep.groupby(["axis","week","metric","method"]).mean())
    rms.rename("rmse").to_csv(args.out/"scores.csv")
    report={"script_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"panel_sha256":sha256(args.panel.read_bytes()).hexdigest(),
            "source_f0_sha256":sha256(src.read_bytes()).hexdigest(),"training":diag,
            "support":"All W4 values are external to fitting. W4 paired branch uses numbers 1 and 2; endpoint/change include I4 for number 3. W3 tests a held number with W3 available on the other two.",
            "definition":"k0=C2-I2, k1=C3-I3 from other-number RNA means. At W4 independent OFF impulses at weeks 2/4 imply C4-I4=k0+k2. Prespecified k2=0, k1, or k1*(k0.dot(k1)/k0.dot(k0)). Beta has no sign constraint.",
            "anchors":"Continuous C4 = C3 or C3+(C3-C2). Both arms optionally carry the same held acute minus calibration acute offset. These anchors and offsets cancel in equal-week contrasts.",
            "prior_overlap":"The original direct_W3_mean_add_week2 predicts the zero-tail branch exactly, and direct_W3_path_add_week2 predicts the carry-tail branch exactly. New here are signed projected tail and explicit continuous-arm anchors.",
            "week4":{}}
    for axis in ("f0","broad"):
        data={}
        for method in sorted(df.method.unique()):
            pair=byrep.loc[(axis,4,"branch",method)]
            assert set(pair.index)=={1,2}
            data[method]={m:float(rms.loc[(axis,4,m,method)]) for m in ("endpoint","change_from_W1","change_from_previous","branch")}
            data[method]["branch_by_number"]={str(i):float(np.sqrt(v)) for i,v in pair.items()}
        report["week4"][axis]=data
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
