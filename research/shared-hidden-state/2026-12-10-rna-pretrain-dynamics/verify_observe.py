"""Audit a one-time, eight-gene checkpoint observation against an input-matched direct baseline."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from verify import balance, check_fit, linear, require
from verify_capacity import donors, step
from verify_joint import archive, compare


def check_rows(d,cap,p):
    i,j=p["first"],p["last"]
    np.testing.assert_array_equal(i,cap["first"])
    np.testing.assert_array_equal(j,cap["last"])
    np.testing.assert_array_equal(d["target_id"][i],d["source_id"][j])
    for key in ("split","trajectory_id","group_id","background_id"):
        np.testing.assert_array_equal(d[key][i],d[key][j])
    return i,j


def weighted_score(pred,truth,group,trajectory):
    valid=np.isfinite(pred).all(1)
    group=group[valid]
    w=balance(group,trajectory[valid])
    delta=pred[valid].astype(float)-truth[valid].astype(float)
    rmse=np.sqrt(np.mean(delta**2,axis=1))
    by={str(g):float(np.average(rmse[group==g],weights=w[group==g])) for g in np.unique(group)}
    return by,float(w@rmse)


def variance_panel(d,capw):
    tr=np.flatnonzero(d["split"]=="train");n=len(d["split"])
    st=np.r_[d["background_id"][tr],d["background_id"][tr]]
    g=np.tile(d["group_id"][tr],2);traj=np.tile(d["trajectory_id"][tr],2)
    ids=np.r_[d["source_id"][tr],d["target_id"][tr]]
    times=np.r_[d["source_time_hours"][tr],d["source_time_hours"][tr]+d["elapsed_hours"][tr]]
    measured=(d["source_mask"][tr]&d["target_mask"][tr]).all(0)
    shared=np.flatnonzero(measured)
    np.testing.assert_array_equal(shared,capw["shared_axes"])
    X=np.vstack((d["source_rna"][tr][:,shared],d["target_rna"][tr][:,shared]))
    w=balance(st,g,traj,ids)
    compare(w,capw["reader_node_weight"][np.r_[tr,n+tr]],"training population origins",1e-9)
    residual=X.copy()
    for study in np.unique(st):
        for time in np.unique(times[st==study]):
            batch=(st==study)&(times==time)
            bw=balance(g[batch],traj[batch],ids[batch])
            residual[batch]-=np.average(X[batch],axis=0,weights=bw)
    variance=np.average(residual**2,axis=0,weights=w)
    order=sorted(range(len(shared)),key=lambda k:(-variance[k],shared[k]))
    return shared[order[:8]],variance


def gain_fit(x,y,weights,penalty):
    weights=weights/weights.sum()
    mean,intercept=weights@x,weights@y
    std=np.sqrt(weights@(x-mean)**2)
    std[std<1e-8]=1
    std*=np.sqrt(x.shape[1])
    A=(x-mean)/std
    coef=np.linalg.solve(A.T@(weights[:,None]*A)+penalty*np.eye(A.shape[1]),A.T@(weights[:,None]*(y-intercept)))
    return lambda obs:(obs-mean)/std@coef+intercept


def updates(d,basep,basew,w,p,s,i,j,panel):
    np.testing.assert_array_equal(p["donor_window"],basep["donor_window"])
    swap=donors(d,i,j,p["donor_window"])
    names=basew["studies"]; study=np.searchsorted(names,d["background_id"][i])
    support=basew["support"]
    score=support.copy();score[:,panel]=False
    np.testing.assert_array_equal(score,p["score_support"]);np.testing.assert_array_equal(score,w["score_support"])
    slopes,bias,ref=basew["predict4_reader_slope"],basew["predict4_reader_bias"],basew["rna_reference"]
    level=basew["stage_index"];n=len(d["split"])
    mid=basep["predict4_mid_z"]
    real=d["source_rna"][np.ix_(j,panel)]
    forecast=mid@slopes[:,panel]+bias[panel]+ref[np.ix_(level[j],panel)]
    compare(real,p["measured_panel"],"only eight mid measurements",2e-9)
    compare(forecast,p["forecast_panel"],"open-loop eight-gene forecast",2e-9)
    innovation=real-forecast
    split=d["split"][i];pool=d["group_id"][i];traj=d["trajectory_id"][i]
    tr=np.flatnonzero(split=="train");va=np.flatnonzero(split=="val")
    np.testing.assert_array_equal(w["train_windows"],tr);np.testing.assert_array_equal(w["validation_windows"],va)
    group_w=balance(study[tr],pool[tr],traj[tr]);validation_w=balance(study[va],pool[va],traj[va])
    compare(group_w,w["gain_fit_weight"],"training calibration units",2e-9)
    # Full measured midpoint latent coordinates are used here only for training.
    y=basep["predict4_true_mid_z"][tr]-mid[tr]
    t=d["source_time_hours"][j]/basew["time_unit"][study]
    h=d["elapsed_hours"][j]/basew["time_unit"][study]
    def end(z,rr):
        zz=step(basew,"predict4",z,t[rr],h[rr],study[rr],len(names))
        return zz,np.where(support[study[rr]],zz@slopes+bias+ref[level[n+j[rr]]],np.nan)
    grid=np.array([.001,.01,.1,1.,10.])
    selection=[]
    for alpha in grid:
        fn=gain_fit(innovation[tr],y,group_w,alpha)
        _,prediction=end(mid[va]+fn(innovation[va]),va)
        valid=score[study[va]]
        residual=np.where(valid,prediction-d["target_rna"][j[va]],0.)
        selection.append(validation_w@np.sqrt(np.sum(residual**2,axis=1)/valid.sum(1)))
    compare(w["validation_grid"],np.column_stack((grid,selection)),"gain selection on held validation endpoints",2e-9)
    alpha=grid[np.argmin(selection)]
    require(alpha==w["selected_penalty"]==s["selected_penalty"],"gain regularization")
    mean_innov=np.empty_like(innovation)
    for phase in np.unique(level[j]):
        rows=tr[level[j[tr]]==phase]
        mean_innov[level[j]==phase]=np.average(innovation[rows],axis=0,weights=balance(pool[rows],traj[rows]))
    compare(p["stage_innovation"],mean_innov,"training-stage innovation",2e-9)
    check_fit(w,"gain",innovation[tr],y,group_w,alpha)
    check_fit(w,"fixed",innovation[tr],y,group_w,.1)
    gain=gain_fit(innovation[tr],y,group_w,alpha)
    fixed=gain_fit(innovation[tr],y,group_w,.1)
    donor=p["donor_window"];ok=donor>=0
    alternative=np.full_like(innovation,np.nan)
    alternative[ok]=real[donor[ok]]-forecast[ok]
    all_rows=np.arange(len(i))
    # Inputs below consist of the prediction, scheduled time, and an 8-column
    # observation. They do not contain any held full midstate or future RNA.
    zz={"blind":mid,"update":mid+gain(innovation),"fixed":mid+fixed(innovation),
        "stage":mid+gain(mean_innov),"swap":mid+gain(alternative)}
    for key,z in zz.items():
        check_end,check_rna=end(z,all_rows)
        compare(z,p[key+"_mid_z"],key+" post-assimilation state",2e-8)
        compare(check_end,p[key+"_end_z"],key+" second step",2e-8)
        compare(check_rna,p[key+"_rna"],key+" future readout",2e-8)
    for a,b in (("fullrestart_mid_z","predict4_true_mid_z"),("fullrestart_end_z","predict4_restart_z"),
                ("fullrestart_rna","predict4_restart_rna"),("blind_rna","predict4_open_rna")):
        compare(p[a],basep[b],a+" parent identity",2e-8)
    return real,swap


def direct(d,basew,w,p,real,i,j,panel):
    grid=(.001,.01,.1,1.,10.)
    for a,study in enumerate(basew["studies"]):
        name=f"direct_s{a}"
        rows=np.flatnonzero(d["background_id"][i]==study)
        role=d["split"][i[rows]]; group=d["group_id"][i[rows]]; traj=d["trajectory_id"][i[rows]]
        tr=role=="train";val=role=="val"
        q=balance(group[tr],traj[tr]);qv=balance(group[val],traj[val])
        stages,tag=np.unique(p["schedule"][rows],axis=0,return_inverse=True)
        np.testing.assert_array_equal(stages,w[name+"_schedule"])
        axes=np.flatnonzero(basew["support"][a]); eligible=~np.isin(axes,panel)
        np.testing.assert_array_equal(axes,w[name+"_axes"])
        target=d["target_rna"][np.ix_(j[rows],axes)]
        native=d["source_z"][i[rows]]
        blocks={"target":target,"source":d["source_rna"][np.ix_(i[rows],axes)],"native":native,"panel":real[rows]}
        design={}
        for key,data in blocks.items():
            ref=[]
            for k in range(len(stages)):
                dense=(tag==k)&tr
                ref.append(np.average(data[dense],axis=0,weights=balance(group[dense],traj[dense])))
            ref=np.stack(ref)
            delta=data-ref[tag]
            mu=q@delta[tr]
            compare(w[name+"_"+key+"_reference"],ref,key+" training schedule average",2e-8)
            compare(w[name+"_"+key+"_mean"],mu,key+" training offset",2e-8)
            if key=="target":
                target_ref=ref[tag]+mu
                continue
            delta-=mu
            scale=np.sqrt(q@delta[tr]**2)
            scale[scale<1e-8]=1.
            scale*=np.sqrt(data.shape[1])
            compare(scale,w[name+"_"+key+"_scale"],key+" training scale",2e-8)
            design[key]=delta/scale
        weighted={k:np.sqrt(q)[:,None]*v[tr] for k,v in design.items()}
        gram={k:v@v.T for k,v in weighted.items()}
        cross={k:design[k][val]@v.T for k,v in weighted.items()}
        # Only the endpoints' non-marker coordinates enter validation score selection.
        y=np.sqrt(q)[:,None]*(target-target_ref)[tr]
        error0=(target_ref[val]-target[val])[:,eligible]
        check=[]
        for native_w in (0.,1.):
            for obs_w in (0.,.1,1.,10.):
                K=gram["source"]+native_w*gram["native"]+obs_w*gram["panel"]
                C=cross["source"]+native_w*cross["native"]+obs_w*cross["panel"]
                l,v=np.linalg.eigh(K)
                left,right=C@v,v.T@y[:,eligible]
                for alpha in grid:
                    error=error0+(left/(np.maximum(l,0)+alpha))@right
                    check.append([native_w,obs_w,alpha,qv@np.sqrt(np.mean(error**2,axis=1))])
        check=np.array(check)
        compare(w[name+"_validation_grid"],check,"direct validation search",2e-8)
        for label in ("direct0","direct8"):
            candidates=check if label=="direct8" else check[check[:,1]==0]
            nw,ow,alpha,_=candidates[candidates[:,3].argmin()]
            compare(w[name+"_"+label+"_block_weight"],[1.,nw,ow],"direct block eligibility",1e-10)
            require(w[name+"_"+label+"_penalty"]==alpha,"direct penalty")
            K=gram["source"]+nw*gram["native"]+ow*gram["panel"]
            dual=np.linalg.solve(K+alpha*np.eye(len(q)),y)
            pred=target_ref.copy()
            for key,mult in (("source",1.),("native",nw),("panel",ow)):
                slope=mult*(weighted[key].T@dual)
                compare(w[name+"_"+label+"_"+key+"_coef"],slope,"direct "+key+" coefficient",3e-8)
                pred+=design[key]@slope
            compare(p[label+"_rna"][np.ix_(rows,axes)],pred,"origin and allowed midpoint genes",3e-8)


def metrics(p,summary,score_support,studies):
    cnt=0
    for a,study in enumerate(studies):
        axes=np.flatnonzero(score_support[a])
        require(len(axes)==summary["scored_genes"][study],"unobserved-gene endpoint count")
        for role,records in summary["by_study"][study].items():
            class_rows=(p["split"]==role)&(p["background_id"]==study)
            for key,result in records.items():
                rows=class_rows.copy()
                if key=="swap":
                    rows &= p["donor_window"]>=0
                group=p["group_id"][rows];trajectory=p["trajectory_id"][rows]
                x=p[key+"_rna"][rows][:,axes];y=p["end_rna"][rows][:,axes]
                require(np.isfinite(x).all() and np.isfinite(y).all(),"incomplete non-marker gene score")
                by,total=weighted_score(x,y,group,trajectory)
                require(set(by)==set(result["pools"]) and len(group)==result["n"],"scored physical units")
                compare(result["rmse"],total,"pooled RMSE",2e-9)
                for g,v in by.items():
                    compare(v,result["pools"][g]["rmse"],"physical pool RMSE",2e-9)
                    require(result["pools"][g]["n"]==np.count_nonzero(group==g),"scored trajectories")
                cnt+=1
    return cnt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("edges","capacity","joint","out"):
        parser.add_argument("--"+k,type=Path,required=True)
    args=parser.parse_args()
    summary=json.loads((args.out/"summary.json").read_text(encoding="utf8"))
    parent=json.loads((args.capacity/"summary.json").read_text(encoding="utf8"))
    for path,digest in ((args.edges,summary["edge_sha256"]),
                        (args.joint/"weights.npz",parent["joint_weights_sha256"]),
                        (args.capacity/"weights.npz",summary["capacity_weights_sha256"]),
                        (args.capacity/"predictions.npz",summary["capacity_predictions_sha256"])):
        require(hashlib.sha256(path.read_bytes()).hexdigest()==digest,"input hash "+path.name)
    d=archive(args.edges)
    capw=archive(args.capacity/"weights.npz")
    cap=archive(args.capacity/"predictions.npz")
    w=archive(args.out/"weights.npz")
    p=archive(args.out/"predictions.npz")
    i,j=check_rows(d,cap,p)
    panel,var=variance_panel(d,capw)
    for seen in (p["panel_indices"],w["panel_indices"],summary["panel_indices"]):
        np.testing.assert_array_equal(panel,seen)
    compare(w["shared_training_variance"],var,"train-only marker ranking",2e-8)
    require(len(set(panel))==8,"eight distinct midpoint genes")
    for k in ("first","last","split","group_id","trajectory_id","background_id","direct_rna","common_rna","end_rna"):
        np.testing.assert_array_equal(cap[k],p[k])
    tag=np.column_stack((d["source_time_hours"][i],d["elapsed_hours"][i],d["elapsed_hours"][j]))
    np.testing.assert_array_equal(p["schedule"],tag)
    real,swap=updates(d,cap,capw,w,p,summary,i,j,panel)
    direct(d,capw,w,p,real,i,j,panel)
    receipt={"verified":True,"marker_names":d["feature_names"][panel].tolist(),
             "held_checkpoint_genes":len(panel),"origin_only_direct":"direct0","same_panel_direct":"direct8",
             "eligible_genes":summary["scored_genes"],"H2_windows":len(i),"swap":swap,
             "nonmarker_score_records":metrics(p,summary,p["score_support"],w["studies"]),
             "control":"Full restart uses full measured checkpoint only as a separately labeled comparison.",
             "risk":"Measured population snapshots from previously examined culture splits."}
    (args.out/"observation_verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
