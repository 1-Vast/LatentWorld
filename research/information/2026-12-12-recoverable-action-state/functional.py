"""Predict a cut exposure correction from earlier scans, with frozen functional flows."""

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from branch_fit import menus
from serial_flow import cut_indices, evolve, flow_features, load


def response(c,rates,coef,kind,lines,start,end,state=None):
    initial=evolve(c,[start],rates)[0] if state is None else state.copy()
    final=evolve(c,[end],rates,start=start,state=initial)[0]
    return float(flow_features(c,np.array([end-start]),(final-initial)[None,:],kind,lines)[0]@coef)


def local_observation(c,cut,lo,hi,rates,coef,variant,lines):
    indices=np.flatnonzero((c.time>=cut+lo)&(c.time<=cut+hi))
    if len(indices)<3 or c.time[indices[-1]]-c.time[indices[0]]<8:
        return None
    p,k=indices[[0,-1]]
    x,y=c.time[[p,k]]
    model_prior=evolve(c,[x],rates,start=min(0.,x))[0]
    base=response(c,rates,coef,variant,lines,x,y,model_prior)
    changed=model_prior.copy()
    changed[-1]+=1
    j=response(c,rates,coef,variant,lines,x,y,changed)-base
    if abs(j)<1e-5:
        return None
    measured=(c.count[k]-c.count[p]-base)/j
    estimated=np.clip(model_prior[-1]+measured,0,c.dose)-model_prior[-1]
    actual=evolve(c,[x,cut],rates,start=min(0.,x))
    pred=evolve(c,[cut],rates,start=x,state=model_prior+np.array([0,0,0,estimated]))[0]
    return pred[-1]-actual[-1,-1],float(c.count[k]-c.count[p]),c.count[k]


def prep(c,cut,rates,coef,variant,lines):
    now=c.time[np.searchsorted(c.time,cut)-1]
    h0=local_observation(c,now,-76,-51,rates,coef,variant,lines)
    h1=local_observation(c,now,-27,-2,rates,coef,variant,lines)
    if h0 is None or h1 is None:
        return None
    r=evolve(c,[now],rates)[0][-1]
    x=np.r_[[c.line==name for name in lines],c.dose,c.growth,r,h0]
    early=c.time[np.searchsorted(c.time,now-51,side="right")-1]
    assert early<=now-51 and early<now-27
    return now,early,x,float(h1[0]),float(h0[0])


def ridge(x,y,alpha=.04):
    m=x.mean(0)
    s=np.maximum(x.std(0),1e-7)
    f=(x-m)/s
    b=np.linalg.solve(f.T@f/len(f)+alpha*np.eye(f.shape[1]),f.T@(y-y.mean(0))/len(f))
    return m,s,b,y.mean(0)


def predict_ridge(x,p):
    mean,scale,coef,center=p
    return (x-mean)/scale@coef+center


def run(data,manifest,frozen,branch_source,out):
    raw=load(data)
    shallow=[c for c in raw if c.split=="train"]
    deep=[c for c in raw if c.split=="test"]
    assert set(c.plate for c in shallow).isdisjoint(c.plate for c in deep)
    declared=json.loads(manifest.read_text())
    prior=json.loads(frozen.read_text())
    branch=json.loads(branch_source.read_text())
    lines=prior["lines"]
    out.mkdir(exist_ok=True,parents=True)
    allscores=[]
    checked=[]
    for variant in ("linear","feedback"):
        rates=prior["models"][variant]["config"]
        coef=np.asarray(branch["fits"][variant]["coefficients"])
        source=[]
        for group in menus(shallow):
            for c,arm,_,observed in group["rows"]:
                obs=prep(c,group["decision"],rates,coef,variant,lines)
                if obs is not None:
                    source.append((c.plate,c.well,group["decision"],obs,arm,observed))
        assert len({(p,w,t) for p,w,t,*_ in source})==len(source)
        trainx=np.stack([item[2] for _,_,_,item,_,_ in source])
        trainy=np.array([item[3] for _,_,_,item,_,_ in source])
        plates=np.array([p for p,*_ in source])
        params=ridge(trainx,trainy)
        common=ridge(trainx[:,:-3],trainy)
        arms=np.array([a for _,_,_,_,a,_ in source],dtype=float)
        direct=ridge(np.column_stack([trainx,arms,trainx*arms[:,None]]),
                     np.array([y for _,_,_,_,_,y in source]))
        holdout=np.zeros(len(plates))
        for p in np.unique(plates):
            use=plates!=p
            holdout[~use]=predict_ridge(trainx[~use],ridge(trainx[use],trainy[use]))
        checked.append(dict(variant=variant,source_plates=np.unique(plates).tolist(),
                            source_rows=len(source),by_plate=[int((plates==a).sum()) for a in np.unique(plates)],
                            cut_source_Lopo_RMSE=float(np.sqrt(np.mean((holdout-trainy)**2))),
                            cut_source_no_correction_RMSE=float(np.sqrt(np.mean(trainy**2)))))
        for menu in declared["menus"]:
            clock=menu["cut_h"]
            depths=(menu["stop_pulses"],menu["redose_pulses"])
            group=[c for c in deep if c.plate==menu["plate"] and len(c.pulse) in depths]
            future=next(c.pulse for c in group if len(c.pulse)==depths[1])
            inputs=[(c,prep(c,clock,rates,coef,variant,lines)) for c in group]
            eligible=[(c,o) for c,o in inputs if o is not None]
            times,actual,units,acts,cuts=[],[],[],[],[]
            methods=("prior","common_recover","early_recover","prefix_propagated","swapped_recovery","measured_proxy")
            output={k:[] for k in (*methods,"same_information_direct")}
            for i,(c,(now,early,x,meas,known)) in enumerate(eligible):
                _,k,end=cut_indices(c,clock,48)
                assert c.time[k]==now
                units.append(c.well);times.append((early,now,c.time[end]))
                act=int(len(c.pulse)==depths[1]);acts.append(act)
                actual.append(float(c.count[end]-c.count[k]))
                original=evolve(c,[now],rates)[0]
                prediction=float(predict_ridge(x,params))
                neighbor=next((j for j in range(i+1,len(eligible)) if len(eligible[j][0].pulse)==len(c.pulse)),None)
                if neighbor is None:
                    neighbor=next(j for j,(other,_) in enumerate(eligible) if len(other.pulse)==len(c.pulse))
                sizes=(0.,float(predict_ridge(x[:-3],common)),prediction,known,
                       float(predict_ridge(eligible[neighbor][1][2],params)),meas)
                cuts.append(sizes)
                for mode,size in zip(methods,sizes):
                    z=original.copy()
                    z[-1]=np.clip(original[-1]+size,0,c.dose)
                    output[mode].append([response(replace(c,pulse=future[:p]),rates,coef,variant,lines,
                                                   now,c.time[end],z) for p in depths])
                output["same_information_direct"].append([float(predict_ridge(np.r_[x,a,a*x],direct))
                                                           for a in (0.,1.)])
            y,a=np.asarray(actual),np.asarray(acts)
            assert len(y) and all(np.count_nonzero(a==v)>=6 for v in (0,1))
            label=y[a==1].mean()-y[a==0].mean()
            buf={k:np.array(v) for k,v in output.items()}
            for i,(mode,pred) in enumerate(buf.items()):
                diff=pred[:,1]-pred[:,0]
                branch_delta=.5*(diff[a==0].mean()+diff[a==1].mean())
                factual=(pred[np.arange(len(a)),a]-y)**2
                actual_proxy=np.array(cuts)[:,-1]
                regret=abs(label) if np.sign(label)!=np.sign(branch_delta) else 0.
                allscores.append(dict(variant=variant,plate=menu["plate"],depth=depths[1],method=mode,
                                      actual_branch=label,branch=branch_delta,regret=regret,
                                      factual_rmse=np.sqrt(.5*(factual[a==0].mean()+factual[a==1].mean())),
                                      cut_proxy_rmse=(np.sqrt(np.mean((np.array(cuts)[:,i]-actual_proxy)**2))
                                                      if mode in methods else ""),
                                      n_stop=int(np.count_nonzero(a==0)),n_redose=int(np.count_nonzero(a==1))))
            np.savez_compressed(out/f"{variant}_{menu['plate']}_{depths[1]}.npz",acts=a,actual=y,
                                wells=units,real_hours=times,precut_innovation=cuts,
                                early_weight=params[2],**buf)
    with (out/"FUNCTIONAL.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(allscores[0]))
        writer.writeheader();writer.writerows(allscores)
    (out/"SOURCE_CV.json").write_text(json.dumps(checked,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for key in ("data","manifest","frozen","branch","output"):
        p.add_argument(key,type=Path)
    a=p.parse_args()
    run(a.data,a.manifest,a.frozen,a.branch,a.output)
