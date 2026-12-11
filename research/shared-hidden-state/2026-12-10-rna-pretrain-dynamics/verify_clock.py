"""Verify endpoint-only fits and one-training-culture clock selection from the archived RNA populations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse.linalg import expm_multiply

from verify import balance, check_fit, linear, require


GRID = np.arange(-8,9)/10
DAYS = {"Cuomo": (1,2,3), "Jerber": (11,30,52)}
close = np.testing.assert_allclose
same = np.testing.assert_array_equal


def load(path):
    with np.load(path,allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def score(pred,truth,group):
    keep = np.isfinite(pred).all(1)
    rmse = np.sqrt(np.mean((pred[keep]-truth[keep])**2,axis=1))
    by = {str(g):float(rmse[group[keep]==g].mean()) for g in np.unique(group[keep])}
    return {"by_pool":by,"n":int(keep.sum()),"mean":float(np.mean(list(by.values()))) if by else None}


def check_score(got,ref):
    require(got["n"]==ref["n"] and set(got["by_pool"])==set(ref["by_pool"]), "evaluation-unit coverage")
    for g,v in got["by_pool"].items():
        close(v, ref["by_pool"][g], atol=2e-9)
    if got["n"]:
        close(got["mean"], ref["mean"], atol=2e-9)
    else:
        require(ref["mean"] is None,"unsupported swap must be omitted")


def endpoints(d,w):
    pairs = []
    # Link physical population IDs and protocol clocks, independent of archive row order.
    src = {p:k for k,p in enumerate(d["source_id"])}
    for key,days in DAYS.items():
        a,m,b = np.array(days)*24
        for k in np.flatnonzero((d["background_id"]==key) & (d["source_time_hours"]==a)):
            l = src.get(d["target_id"][k])
            if l is None or d["source_time_hours"][l]!=m or m+d["elapsed_hours"][l]!=b:
                continue
            require(a+d["elapsed_hours"][k]==m and d["trajectory_id"][k]==d["trajectory_id"][l], "link or interval")
            pairs.append((k,l))
    i,j = np.array(pairs).T
    tr = d["split"][i]=="train"
    endpoints = list(d["source_id"][i[tr]]) + list(d["target_id"][j[tr]])
    hidden = set(d["source_id"][j])
    require(not set(endpoints)&hidden, "hidden population is visible in endpoint fits")
    require(set(zip(i[tr],j[tr]))==set(zip(w["train_source_edge"],w["train_terminal_edge"])), "field training rows")
    same(np.sort(endpoints),np.sort(w["train_population_ids"]))
    same(np.sort(d["trajectory_id"][i[tr]]),np.sort(w["train_trajectory"]))
    s,g,traj = (d[key][i[tr]] for key in ("background_id","group_id","trajectory_id"))
    q = balance(s,g,traj)
    z0,z1 = d["source_z"][i[tr]],d["target_z"][j[tr]]
    z = np.vstack((z0,z1))
    qn = balance(np.tile(s,2),np.tile(g,2),np.tile(traj,2),endpoints)
    mu = np.average(z,axis=0,weights=qn)
    sd = np.sqrt(np.average((z-mu)**2,axis=0,weights=qn))
    sd[sd<1e-8] = 1.
    close(mu,w["latent_mean"],atol=2e-9)
    close(sd,w["latent_scale"],atol=2e-9)
    z0, delta = (z0-mu)/sd, (z1-z0)/sd
    levels = np.unique(s)
    same(levels,w["studies"])
    dummy = s[:,None] == levels[None,1:]
    points, masses = np.polynomial.legendre.leggauss(3)
    x = np.vstack([np.column_stack((z0+(1+r)*delta/2,dummy)) for r in points])
    check_fit(w,"phase_field",x,np.tile(delta,(3,1)),np.concatenate([q*v/2 for v in masses]),.1)
    return i,j


def propagate(z,g,dt):
    homogeneous = np.column_stack((z,np.ones(len(z))))
    return expm_multiply(dt*g.T,homogeneous.T).T[:,:-1]


def best_index(loss):
    return min(range(len(GRID)),key=lambda n:(loss[n],abs(GRID[n]),GRID[n]))


def study_replay(d,w,p,rep,study,idx,expected):
    i,j = p["first"],p["last"]
    require(len(i)==len(expected) and set(zip(i,j))==expected,"eligible trajectory coverage")
    for k,raw,rows in (("split","split",i),("group","group_id",i),("trajectory","trajectory_id",i),
                       ("source_id","source_id",i),("mid_id","source_id",j),("end_id","target_id",j)):
        same(p[k],d[raw][rows])
    group,traj,split = p["group"],p["trajectory"],p["split"]
    tr = split=="train"
    q = balance(group[tr],traj[tr])
    prefix = f"s{idx}"
    axes = np.flatnonzero((d["source_mask"][i[tr]] & d["target_mask"][j[tr]]).all(0))
    same(axes,w[prefix+"_axes"])
    same(axes,p["genes"])
    same(d["feature_names"][axes],p["feature_names"])
    same(p["e_grid"],GRID)
    hours=np.array(DAYS[study])*24
    same(hours,p["physical_hours"])
    u=(hours[1]-hours[0])/(hours[2]-hours[0])
    close(u,rep["phase"])
    a,b = w["latent_mean"],w["latent_scale"]
    z,zm,z1 = [(d[side+"_z"][rows]-a)/b for side,rows in (("source",i),("source",j),("target",j))]
    x,xm,x1 = [d[side+"_rna"][rows][:,axes] for side,rows in (("source",i),("source",j),("target",j))]
    for space,start,mid,end in (("z",z,zm,z1),("rna",x,xm,x1)):
        for tag,real in (("source_",start),("true_mid_",mid),("true_end_",end)):
            close(p[tag+space],real,atol=1e-9)
        check_fit(w,prefix+"_direct_"+space,start[tr],end[tr],q,.1)
        direct=linear(w,prefix+"_direct_"+space,start)
        cm0,cm1=q @ start[tr], q @ end[tr]
        for tag,real in (("direct_end_",direct),("direct_mid_",start+u*(direct-start)),
                         ("common_end_",np.broadcast_to(cm1,end.shape)),
                         ("common_mid_",np.broadcast_to((1-u)*cm0+u*cm1,end.shape))):
            close(p[tag+space],real,atol=1e-8)
    reader=prefix+"_reader"
    check_fit(w,reader,np.vstack((z[tr],z1[tr])),np.vstack((x[tr],x1[tr])),np.tile(q/2,2),.1)
    # Build the affine generator algebraically from standardized regression weights.
    coef = w["phase_field_coef"]/w["phase_field_scale"][:,None]
    dummy = (w["studies"][1:]==study).astype(float)
    intercept = w["phase_field_bias"]-w["phase_field_mean"] @ coef + dummy @ coef[z.shape[1]:]
    gen = np.zeros((z.shape[1]+1,z.shape[1]+1))
    gen[:-1,:-1],gen[-1,:-1] = coef[:z.shape[1]],intercept
    close(gen,w[prefix+"_generator"],atol=2e-9)
    end = propagate(z,gen,1)
    close(end,p["pred_end_z"],atol=2e-8)
    close(linear(w,reader,end),p["pred_end_rna"],atol=2e-8)
    donor = p["donor_window"]
    valid = donor>=0
    for n,k in enumerate(donor):
        candidates=(group!=group[n]) & (split==split[n])
        require((k>=0 and candidates[k]) if candidates.any() else k==-1,"swap support and units")
    phase = u+GRID*np.sin(np.pi*u)/np.pi
    require((np.abs(GRID)<1).all() and (np.diff(phase)>0).all(),"ordered monotone clocks")
    curve_u=np.unique([0.,.25,.5,.75,1.,u])
    close(hours[0]+curve_u*(hours[2]-hours[0]),p["curve_hours"])
    endpoint_error=0.
    for n,(e,at) in enumerate(zip(GRID,phase)):
        mid=propagate(z,gen,at)
        two_steps=propagate(mid,gen,1-at)
        endpoint_error=max(endpoint_error,float(np.abs(two_steps-end).max()))
        close(two_steps,end,atol=2e-8)
        for k,uu in enumerate(curve_u):
            close(propagate(z,gen,uu+e*np.sin(np.pi*uu)/np.pi),p["curve_z"][n,k],atol=2e-8)
        wrong=np.full_like(z,np.nan)
        wrong[valid]=z[valid]+mid[donor[valid]]-z[donor[valid]]
        alt=np.full_like(z,np.nan)
        if valid.any():
            alt[valid]=propagate(wrong[valid],gen,1-at)
        for name,zz in (("pred_mid",mid),("restart_end",propagate(zm,gen,1-at)),("swap_end",alt)):
            close(zz,p[name+"_z"][n],atol=2e-8)
            close(linear(w,reader,zz),p[name+"_rna"][n],atol=2e-8)
    selectors,comparisons=clock_scores(p,rep,phase)
    return {"paths":len(i),"train_pools":len(selectors),"held_test_pools":len(set(group[split=="test"])),
            "common_endpoint_max_abs":endpoint_error,"macro_score_records":comparisons,
            "matched_single_anchor_direct":selectors}


def clock_scores(p,rep,phase):
    group,split = p["group"],p["split"]
    z,x = p["source_z"],p["source_rna"]
    zm,xm = p["true_mid_z"],p["true_mid_rna"]
    dz = z[None]+phase[:,None,None]*(p["direct_end_z"]-z)
    dx = x[None]+phase[:,None,None]*(p["direct_end_rna"]-x)
    pools=np.unique(group[split=="train"])
    require(set(rep["anchors"])==set(pools),"one rotation per eligible training culture")
    count=0
    for role in ("val","test"):
        use = split==role
        scoring=rep["by_role"][role]
        for n,e in enumerate(GRID):
            ref=scoring["clocks"][str(e)]
            for key,table in ref.items():
                target=p[("true_mid_" if key.startswith("pred_mid_") else "true_end_")+key.rsplit("_",1)[1]]
                check_score(score(p[key][n,use],target[use],group[use]),table)
                count+=1
        for key,table in scoring["endpoint_and_baselines"].items():
            method,target,space=key.split("_")
            prediction_key={"source":"source_"+space,"flow":"pred_end_"+space}.get(method,key)
            check_score(score(p[prediction_key][use],p["true_"+target+"_"+space][use],group[use]),table)
            count+=1
    result={}
    for pool in pools:
        ids=(split=="train") & (group==pool)
        ref=rep["anchors"][pool]
        require(ref["n"]==ids.sum(),"single-anchor line count")
        require(ref["donors"]==len(set(p["source_canonical_donor_id"][ids])),"single-anchor donor count")
        losses={}
        for name,curves,truth in (("flow_z",p["pred_mid_z"],zm),("direct_z",dz,zm),("direct_rna",dx,xm)):
            losses[name]=np.mean((curves[:,ids]-truth[ids])**2,axis=(1,2))
        close(losses["flow_z"],ref["anchor_loss"],atol=2e-9)
        selected={k:best_index(v) for k,v in losses.items()}
        f=selected["flow_z"]
        require(f==ref["selected_index"] and GRID[f]==ref["e"],"anchor selector accessed other units or scored wrong target")
        r={"selected_e":{k:float(GRID[v]) for k,v in selected.items()}}
        for role in ("val","test"):
            use=split==role
            for key,table in ref[role].items():
                check_score(table,rep["by_role"][role]["clocks"][str(GRID[f])][key])
            r[role]={}
            for name,pred,y in (("direct_z",dz[selected["direct_z"]],zm),
                                ("direct_rna_with_z_anchor",dx[selected["direct_z"]],xm),
                                ("direct_rna_with_rna_anchor",dx[selected["direct_rna"]],xm),
                                ("flow_z",p["pred_mid_z"][f],zm),("flow_rna",p["pred_mid_rna"][f],xm)):
                r[role][name]=score(pred[use],y[use],group[use])
        result[str(pool)]=r
    for role,ranges in rep["across_anchor"].items():
        for key,table in ranges.items():
            vals=[rep["anchors"][g][role][key]["mean"] for g in pools]
            for fn in ("mean","min","max","sd"):
                value={"mean":np.mean,"min":np.min,"max":np.max,"sd":np.std}[fn](vals)
                close(value,table[fn],atol=2e-9)
    return result,count


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    d=load(args.edges)
    w=load(args.out/"weights.npz")
    summary=json.loads((args.out/"summary.json").read_text(encoding="utf-8"))
    require(hashlib.sha256(args.edges.read_bytes()).hexdigest()==summary["edge_file_sha256"],"encoded edge source hash")
    require(summary["penalty"]==.1 and summary["midpoint_ids_used_to_fit_field"]==0,"endpoint fit metadata")
    same(summary["e_grid"],GRID)
    same(w["e_grid"],GRID)
    i,j=endpoints(d,w)
    tr=d["split"][i]=="train"
    end_ids=set(d["source_id"][i[tr]])|set(d["target_id"][j[tr]])
    require(len(end_ids)==summary["training_unique_endpoint_ids"] and tr.sum()==summary["training_trajectories"],
            "summary endpoint coverage")
    result={}
    for n,study in enumerate(w["studies"]):
        ids=d["background_id"][i]==study
        p=load(args.out/study/"predictions.npz")
        result[str(study)]=study_replay(d,w,p,summary["studies"][study],study,n,set(zip(i[ids],j[ids])))
    receipt={"verified":True,"source_sha256":summary["edge_file_sha256"],"fit_endpoint_populations":len(end_ids),
             "fit_hidden_midpoint_overlap":len(end_ids&set(d["source_id"][j])),"studies":result,
             "matched_control":"Same 17 phases, direct endpoint ridge, single training culture. RNA also scored at the latent-selected direct clock.",
             "replication":"Repeated clock selectors share the same held cultures. Selector ranges are descriptive."}
    (args.out/"clock_verification.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Verified",len(end_ids),"training node IDs;",{k:r["macro_score_records"] for k,r in result.items()})


if __name__=="__main__":
    main()
