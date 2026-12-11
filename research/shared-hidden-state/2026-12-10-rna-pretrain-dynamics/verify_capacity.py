"""Audit the fixed-eight-dimensional population state and its train-only future-response projection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from verify import balance, check_fit, linear, require
from verify_joint import archive, compare, physical_windows


def paths(d,p):
    pairs=physical_windows(d)
    first,last=p["first"],p["last"]
    require(len(first)==len(pairs) and set(zip(first,last))==pairs, "presence of every H2 origin and terminal")
    for key,raw,rows in (("group_id","group_id",first),("split","split",first),
                          ("trajectory_id","trajectory_id",first),("background_id","background_id",first)):
        np.testing.assert_array_equal(p[key],d[raw][rows])
    return first,last


def donors(d,first,last,donor):
    time=d["source_time_hours"]
    dt=d["elapsed_hours"]
    sessions=np.column_stack((time[first],dt[first],dt[last]))
    study,group,split=(d[k][first] for k in ("background_id","group_id","split"))
    equal_donor=0
    ids=d["source_canonical_donor_id"][first]
    for r,k in enumerate(donor):
        allowed=(sessions==sessions[r]).all(1)&(study==study[r])&(split==split[r])&(group!=group[r])
        require((k>=0 and allowed[k]) if allowed.any() else k==-1,"unsupported exchange")
        if k>=0:
            equal_donor+=int(ids[r]==ids[k])
    return {"supported_windows":int((donor>=0).sum()),"same_canonical_donor_different_culture":equal_donor}


def residual(x,ids,w):
    result=x.copy()
    for k in np.unique(ids):
        rows=ids==k
        result[rows]-=np.average(x[rows],axis=0,weights=w[rows])
    return result


def coordinates(d,w,i,j):
    n=len(d["split"])
    train=d["split"]=="train"
    levels,study=np.unique(d["background_id"],return_inverse=True)
    g,traj=(np.tile(d[k],2) for k in ("group_id","trajectory_id"))
    st,tr=np.tile(study,2),np.tile(train,2)
    ids=np.r_[d["source_id"],d["target_id"]]
    t,h=d["source_time_hours"],d["elapsed_hours"]
    keys,stage=np.unique(np.column_stack((st,np.r_[t,t+h])),axis=0,return_inverse=True)
    same=np.testing.assert_array_equal
    same(w["studies"],levels); same(w["stage_keys"],keys); same(w["stage_index"],stage)
    support=np.array([(d["source_mask"][train&(study==a)] & d["target_mask"][train&(study==a)]).all(0)
                      for a in range(len(levels))])
    shared=np.flatnonzero(support.all(0))
    same(support,w["support"]); same(shared,w["shared_axes"])
    raw=np.where(support[st],np.vstack((d["source_rna"],d["target_rna"])),0.)
    native=np.vstack((d["source_z"],d["target_z"]))
    static=(native-w["static_mean"])/w["static_scale"]@w["static_pca"]/w["pc_sd"]
    vals=[]
    for data,name in ((raw,"rna_reference"),(static,"static_reference")):
        refs=[]
        for k in range(len(keys)):
            sel=tr & (stage==k)
            refs.append(np.average(data[sel],axis=0,weights=balance(g[sel],traj[sel],ids[sel])))
        refs=np.array(refs)
        compare(w[name],refs,name,2e-8)
        vals.append(data-refs[stage])
    y,stat=vals
    edge=np.flatnonzero(train)
    src,tar=np.r_[edge,i[train[i]]],n+np.r_[edge,j[train[i]]]
    hor=np.where(np.arange(len(src))<len(edge),1,2)
    same(w["train_edges"],edge);same(w["pair_source"],src);same(w["pair_target"],tar);same(w["pair_horizon"],hor)
    same(traj[src],traj[tar])
    require(tr[src].all() and tr[tar].all(),"future supervision uses nontraining cases")
    _,task=np.unique(np.column_stack((st[src],stage[src],stage[tar],hor)),axis=0,return_inverse=True)
    same(task,w["pair_task"])
    weight=balance(st[src],hor,g[src],traj[src],task)
    compare(weight,w["pair_weight"],"paired budget",2e-9)
    S=residual(stat[src,:4],task,weight)
    X=residual(y[src][:,shared],task,weight)
    Y=residual(y[tar][:,shared],task,weight)
    sw=np.sqrt(weight)[:,None]
    coeff=np.linalg.pinv(sw*S,rcond=1e-8)@(sw*X)
    compare(w["partial_static"],coeff,"current RNA conditioned on static coordinates",2e-8)
    X=X-S@coeff
    energy=(weight[:,None]*X**2).sum()
    compare(w["source_energy"],energy,"source energy",2e-8)
    A=sw*X/np.sqrt(energy)
    Yw=sw*Y
    cov=A@A.T
    vals,L=np.linalg.eigh(cov)
    vals=np.maximum(vals,0.)
    # Nonzero eigenvalues of the regularized predictive operator can be
    # computed in sample space without reproducing the production SVD.
    response=Yw@Yw.T
    shrink=(vals/(vals+.1))**.5
    top=np.linalg.eigvalsh(shrink[:,None]*(L.T@response@L)*shrink[None,:])[-4:][::-1]
    U=w["rrr_basis"]; AU=A@U
    compare(AU.T@AU+.1*U.T@U,np.eye(4),"RRR whitening metric",4e-7)
    compare(A.T@(response@AU),(A.T@AU+.1*U)*top,"top conditional RRR eigenspace",4e-7)
    compare(np.sqrt(top),w["future_singular"][:4],"leading future singular values",4e-7)
    V=w["variance_basis"]
    compare(V.T@V,np.eye(4),"PCA matched basis",2e-8)
    compare(A.T@(A@V),V*vals[-4:][::-1],"matched leading variance eigenvectors",2e-8)
    coords={"static8":stat}
    # No target value appears in this transform. Each node reads only that
    # node's population RNA, fixed training stage means and frozen projections.
    available=(y[:,shared]-stat[:,:4]@coeff)/np.sqrt(energy)
    for arm,basis in (("predict4",U),("variance4",V)):
        sd=np.linalg.norm(A@basis,axis=0)
        compare(sd,w[arm+"_rna_scale"],arm+" train-only scale",2e-8)
        coords[arm]=np.column_stack((stat[:,:4],available@basis/sd))
    coords["hold4"]=coords["predict4"]
    return coords,(study,st,stage,support,tr,g,traj,ids,y)


def field_x(z,clock,s,K):
    c=np.log1p(clock)
    return np.column_stack((z,c,c*c,s[:,None]==np.arange(1,K)))


def step(w,name,z,t,h,s,K):
    def velocity(zz,tt):
        v=linear(w,name+"_field",field_x(zz,tt,s,K))
        if name=="hold4":
            v[:,4:]=0.
        return v
    dt=h[:,None]/4
    for k in range(4):
        now=t+k*h/4
        tmp=z+dt*velocity(z,now)/2
        z=z+dt*velocity(tmp,now+h/8)
    return z


def reader(z,y,st,support,tr,ws,w,name):
    slope,bias=w[name+"_reader_slope"],w[name+"_reader_bias"]
    for pat in np.unique(support.T,axis=0):
        cols=np.flatnonzero((support.T==pat).all(1))
        if not pat.any():
            compare(slope[:,cols],0,name+" unsupported genes")
            continue
        rows=tr & pat[st]
        q=ws[rows]/ws[rows].sum()
        x=z[rows]; target=y[rows][:,cols]
        mx,my=q@x,q@target
        scale=np.sqrt(q@(x-mx)**2)
        scale[scale<1e-8]=1.
        scale*=np.sqrt(8)
        xc=(x-mx)/scale
        coef=np.linalg.solve(xc.T@(q[:,None]*xc)+.1*np.eye(8),xc.T@(q[:,None]*(target-my)))/scale[:,None]
        compare(slope[:,cols],coef,name+" decoder training",2e-8)
        compare(bias[cols],my-mx@coef,name+" decoder constant",2e-8)


def replay(d,w,p,coords,meta,i,j):
    study,st,stage,support,tr,g,traj,ids,y=meta
    n=len(study); edge=np.flatnonzero(tr[:n]); K=len(support)
    ws=np.zeros(len(st));ws[tr]=balance(st[tr],g[tr],traj[tr],ids[tr])
    we=balance(study[edge],g[edge],traj[edge])
    compare(w["reader_node_weight"],ws,"reader training rows",2e-9)
    compare(w["field_edge_weight"],we,"field training rows",2e-9)
    unit=np.array([np.median(d["elapsed_hours"][tr[:n]&(study==k)]) for k in range(K)])
    compare(unit,w["time_unit"],"training clock scale",2e-9)
    t=d["source_time_hours"]/unit[study]; h=d["elapsed_hours"]/unit[study]
    donor=p["donor_window"]; ok=donor>=0
    mask=support[study[i]]
    for name,z in coords.items():
        require(z.shape==(2*n,8),"capacity changed")
        dz=z[n+edge]-z[edge]
        nodes,mass=np.polynomial.legendre.leggauss(3)
        x=np.vstack([field_x(z[edge]+(1+a)*dz/2,t[edge]+(1+a)*h[edge]/2,study[edge],K) for a in nodes])
        check_fit(w,name+"_field",x,np.tile(dz/h[edge,None],(3,1)),
                  np.concatenate([v*we*h[edge]**2/2 for v in mass]),.1)
        reader(z,y,st,support,tr,ws,w,name)
        if name=="hold4":
            for k in ("field_mean","field_bias","field_scale","field_coef","reader_slope","reader_bias"):
                np.testing.assert_array_equal(w["hold4_"+k],w["predict4_"+k])
        start=z[i]; mid=step(w,name,start,t[i],h[i],study[i],K)
        compare(start,p[name+"_source_z"],name+" start",3e-8)
        compare(mid,p[name+"_mid_z"],name+" predicted midpoint",3e-8)
        compare(z[j],p[name+"_true_mid_z"],name+" observed checkpoint",3e-8)
        compare(z[n+j],p[name+"_true_end_z"],name+" observed endpoint",3e-8)
        def read(zz,nodes):
            return np.where(mask,zz@w[name+"_reader_slope"]+w[name+"_reader_bias"]+w["rna_reference"][stage[nodes]],np.nan)
        compare(read(mid,n+i),p[name+"_mid_rna"],name+" RNA midpoint",3e-8)
        swap=np.full_like(mid,np.nan);whole=swap.copy()
        swap[ok]=start[ok]+mid[donor[ok]]-start[donor[ok]];whole[ok]=mid[donor[ok]]
        compare(swap,p[name+"_swap_mid_z"],name+" swapped displacement",3e-8)
        for method,init in (("open",mid),("restart",z[j]),("skip",start),("swap",swap),("whole_swap",whole)):
            end=step(w,name,init,t[j],h[j],study[j],K)
            compare(end,p[name+"_"+method+"_z"],name+" "+method,3e-8)
            compare(read(end,n+j),p[name+"_"+method+"_rna"],name+" "+method+" RNA",3e-8)
        if name=="hold4":
            np.testing.assert_array_equal(p["hold4_mid_z"][:,4:],p["hold4_source_z"][:,4:])
            np.testing.assert_array_equal(p["hold4_end_z"][:,4:],p["hold4_source_z"][:,4:])


def metrics(w,p,summary):
    count=0
    for a,study in enumerate(w["studies"]):
        mask=w["support"][a]
        for role,entries in summary["by_study"][study].items():
            rows=(p["background_id"]==study)&(p["split"]==role)
            for name,rec in entries.items():
                obs="mid_rna" if name.endswith("_mid_rna") else "end_rna"
                ok=rows.copy()
                if "_swap_" in name:
                    ok &= p["donor_window"]>=0
                y=p[obs][ok][:,mask]
                pred=p[name][ok][:,mask]
                require(len(y)==rec["rows"] and np.isfinite(pred).all(),"scoring coverage")
                _,schedule=np.unique(np.column_stack([p[k][ok] for k in ("start_hours","first_hours","second_hours")]),
                                     axis=0,return_inverse=True)
                g=p["group_id"][ok]
                q=balance(g,p["trajectory_id"][ok])
                e=pred-y
                within_err=residual(pred,schedule,q)-residual(y,schedule,q)
                err=(e**2).mean(1); within=(within_err**2).mean(1)
                null=q@(residual(y,schedule,q)**2).mean(1)
                for key,value in (("rmse",q@np.sqrt(err)),("mse",q@err),("within_mse",q@within),
                                  ("within_null_mse",null)):
                    compare(value,rec[key],key,2e-9)
                if null>0:
                    compare(1-q@within/null,rec["within_r2"],"schedule-centered R2",3e-8)
                for pool,r in rec["pools"].items():
                    k=g==pool; ww=q[k]/q[k].sum()
                    require(k.sum()==r["n"],"pool support")
                    compare(ww@np.sqrt(err[k]),r["rmse"],"culture RMSE",2e-9)
                    compare(ww@within[k],r["within_mse"],"culture centered error",2e-9)
                count+=1
    return count


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("edges","joint","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    args=cli.parse_args()
    d=archive(args.edges);w=archive(args.out/"weights.npz");p=archive(args.out/"predictions.npz")
    s=json.loads((args.out/"summary.json").read_text(encoding="utf8"))
    for k,path in (("edge_features_hash",args.edges),("joint_weights_sha256",args.joint/"weights.npz"),
                   ("joint_predictions_sha256",args.joint/"predictions.npz")):
        require(hashlib.sha256(path.read_bytes()).hexdigest()==s[k],k)
    require((s["rank"],s["rk2_steps"],s["gl_nodes"],s["ridge"])==(8,4,3,.1),"budget")
    with np.load(args.joint/"weights.npz") as prior:
        for k in ("studies","time_unit","support","static_mean","static_scale","static_pca","pc_sd"):
            np.testing.assert_array_equal(prior[k],w[k])
    with np.load(args.joint/"predictions.npz") as prior:
        for k in ("direct_rna","common_rna","first","last","donor_window","end_rna","mid_rna","source_rna"):
            np.testing.assert_array_equal(prior[k],p[k])
    i,j=paths(d,p)
    exchange=donors(d,i,j,p["donor_window"])
    coords,meta=coordinates(d,w,i,j)
    replay(d,w,p,coords,meta,i,j)
    receipt={"verified":True,"rank":8,"predictive_rank":4,"future_supervised_pairs":len(w["pair_source"]),
             "shared_observed_genes":len(w["shared_axes"]),"H2_windows":len(i),"swaps":exchange,
             "culture_score_records":metrics(w,p,s),"response":"paired train-only H1/H2 future group mean RNA",
             "clock":"Known study and scheduled stage select train-only reference means.",
             "hold4":"Same fitted parameters and starting state as predict4. The last four source coordinates remain constant for both open legs.",
             "baseline":"Identical raw-origin direct RNA prediction to the independently verified joint experiment."}
    (args.out/"capacity_verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":
    main()
