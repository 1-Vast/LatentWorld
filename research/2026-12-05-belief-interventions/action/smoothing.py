"""Held-out-well D14 smoothing in log subpopulation counts, given D0 and D28."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import experiment as ex

orig=ex.orig


def wells():
    data=[]
    for line,(slopes,offsets) in orig.CALIBRATION.items():
        fn=orig.SRC/"authors/Validation/_Excel"/(line+"_master_fluorescence_results.xlsx")
        raw=orig.load_raw(fn)[:,1:4]
        for dose in range(3):
            for action,arm in enumerate([5+dose,14+dose,17+dose]):
                for mix in range(3):
                    for well in range(3):
                        obs=raw[arm,mix,well][:,[0,4,8]]
                        if not (obs>0).all():continue
                        yy=np.log(10)*np.array(offsets)[:,None]+np.array(slopes)[:,None]*np.log(obs[1:])
                        data.append(dict(line=line,dose=dose,action=action,m=mix,well=well,
                                         a0=np.exp(yy[:,0]),x=yy[:,0],mid=yy[:,1],end=yy[:,2]))
    return data


def fit(rows,width):
    first=np.stack([r["mid"]-r["x"] for r in rows]);second=np.stack([r["end"]-r["mid"] for r in rows])
    ids=[(r["dose"],r["m"]) for r in rows]; menus=sorted(set(ids))
    scores=[np.mean([u[1]-u[0] for u,g in zip(first,ids) if g==key]) for key in menus]
    groups={}
    for c,part in enumerate(np.array_split(np.argsort(scores,kind="stable"),3)):
        for j in part:groups[menus[j]]=c
    label=np.array([groups[g] for g in ids]);act=np.array([r["action"] for r in rows])
    # Training residuals for each window after accounting for latent class and
    # (for the second leg) its actual action. Floors are in log-count units.
    res1=first.copy();res2=second.copy()
    for c in range(3):
        ix=label==c
        res1[ix]-=first[ix].mean(0)
        for a in range(3):
            ix=(label==c)&(act==a)
            res2[ix]-=second[ix].mean(0)
    v1=np.maximum(.1**2,np.mean(res1**2,axis=0))
    v2=np.stack([np.maximum(.1**2,np.mean(res2[act==a]**2,axis=0)) for a in range(3)])
    x=np.stack([ex.prior_features(r) for r in rows])
    return dict(label=label,act=act,x=x,scale=x.std(0).clip(min=.15),width=width,v1=v1,v2=v2,first=first,second=second)


def smooth(model,row,action,kind):
    logits=-.5*np.mean(((model["x"]-ex.prior_features(row))/model["scale"])**2,axis=1)/model["width"]**2
    p=[];a=[];b=[]
    for c in range(3):
        ix=model["label"]==c
        p.append(np.logaddexp.reduce(logits[ix]))
        a.append(ex.softmax(logits[ix])@model["first"][ix])
        ix=ix&(model["act"]==action)
        b.append(ex.softmax(logits[ix])@model["second"][ix])
    p=ex.softmax(np.array(p));a=np.stack(a);b=np.stack(b)
    if kind=="prior":
        return row["x"]+p@a
    if kind=="reset":
        a=np.repeat(a,len(p),axis=0); b=np.tile(b,(len(p),1));p=np.outer(p,p).ravel()
    var=model["v1"]+model["v2"][action]
    residual=row["end"]-row["x"]-a-b
    weights=ex.softmax(np.log(p.clip(1e-300))-.5*np.sum(residual**2/var,axis=1))
    return row["x"]+weights@(a+model["v1"]/var*residual)


def direct(train,test,param):
    def feature(r):return np.r_[ex.prior_features(r),r["end"]-r["x"],np.eye(3)[r["action"]]]
    fn=orig.fit_fn(np.stack([feature(r) for r in train]),np.stack([r["mid"]-r["x"] for r in train]),*param)
    return np.stack([r["x"] for r in test])+fn(np.stack([feature(r) for r in test]))


def tune(train,family):
    scores=[]
    options=ex.WIDTHS if family=="smooth" else [v for v in ex.DIRECT if family!="ridge" or v[0]=="ridge"]
    for par in options:
        losses=[]
        for d in sorted({r["dose"] for r in train}):
            sub=[r for r in train if r["dose"]!=d]; hold=[r for r in train if r["dose"]==d]
            if family=="smooth":
                model=fit(sub,par); predicted=[smooth(model,r,r["action"],"smooth") for r in hold]
            else:predicted=direct(sub,hold,par)
            losses.extend((np.stack(predicted)-np.stack([r["mid"] for r in hold]))**2)
        scores.append(np.mean(losses))
    return options[int(np.argmin(scores))]


def errors(v,actual):
    def obs(x):
        total=np.logaddexp(*x)
        return np.array([total,np.exp(x[1]-total)])
    return np.r_[np.mean((v-actual)**2),(obs(v)-obs(actual))**2]


def main():
    data=wells();records=[];selected=[];weights={};masked_change=0.
    for line in sorted({r["line"] for r in data}):
        for dose in range(3):
            train=[r for r in data if r["line"]==line and r["dose"]!=dose]
            test=[r for r in data if r["line"]==line and r["dose"]==dose]
            h=tune(train,"smooth"); hp=tune(train,"direct"); ridge=tune(train,"ridge"); model=fit(train,h)
            selected.append(dict(line=line,dose=dose,h=h,direct=hp,ridge_only=ridge))
            for key,v in model.items():weights[f"{line}/{dose}/{key}"]=np.asarray(v)
            reg=direct(train,test,hp)
            ridge_pred=direct(train,test,ridge)
            masked=[{**r,"mid":np.full_like(r["mid"],np.nan)} for r in test]
            reg2=direct(train,masked,hp)
            masked_change=max(masked_change,float(np.max(np.abs(reg-reg2))))
            for r,hid,y,ylin in zip(test,masked,reg,ridge_pred):
                a=r["action"]; actual=r["mid"]
                pred={"observed_D0":[r["x"]],"linear_between_endpoints":[.5*(r["x"]+r["end"])],
                      "D0_only_forecast":[smooth(model,hid,a,"prior")],"same_input_direct":[y],"ridge_only":[ylin],
                      "smooth":[smooth(model,hid,a,"smooth")],"reset":[smooth(model,hid,a,"reset")],
                      "wrong_action":[smooth(model,hid,wrong,"smooth") for wrong in range(3) if wrong!=a]}
                full=smooth(model,r,a,"smooth")
                masked_change=max(masked_change,float(np.max(abs(full-pred["smooth"][0]))))
                records.append(dict(line=line,dose=dose,action=a,m=r["m"],well=r["well"],actual=actual.tolist(),
                                    pred={k:np.asarray(v).tolist() for k,v in pred.items()}))
    result={}
    for line in ["all",*sorted({r["line"] for r in data})]:
        rr=[r for r in records if line=="all" or r["line"]==line]
        out={}
        for method in rr[0]["pred"]:
            se=defaultdict(list)
            for r in rr:
                key=r["line"],r["dose"],r["m"]
                se[key].append(np.mean([errors(np.array(p),np.array(r["actual"])) for p in r["pred"][method]],axis=0))
            mse=np.mean([np.mean(v,axis=0) for v in se.values()],axis=0)
            out[method]=dict(zip(("log_channel_rmse","log_total_rmse","resistant_fraction_rmse"),np.sqrt(mse)))
        result[line]=dict(menus=len(se),wells=len(rr),methods=out)
    assert masked_change==0
    report=dict(input="same-well D0, D28, actual action; D14 hidden",days=[0,14,28],
                outputs=result,hidden_midpoint_label_overwrite_max_difference=masked_change,selection=selected)
    for name,value in (("smoothing-scores",report),("smoothing-predictions",records)):
        Path(name+".json").write_text(json.dumps(value,indent=2 if name.endswith("scores") else None,allow_nan=False))
    np.savez_compressed("smoothing-weights.npz",**weights)


if __name__=="__main__":main()
