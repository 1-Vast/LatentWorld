"""Test whether sparse observed population RNA velocities continue into multiple futures."""
import argparse
import json
from pathlib import Path

import numpy as np

import rna_flow as base
from external import load


HALF_LIFE = 24.
RIDGE = .1
LABELS = ("A_to_B","B_to_A")
SOURCES = ("HUES8","Blake_GSE98411")


def elapsed(hours):
    return -np.expm1(-np.asarray(hours)*np.log(2)/HALF_LIFE)*HALF_LIFE/(24*np.log(2))


def advance(p,v,hours):
    h = np.broadcast_to(hours,(len(v),))[:,None]
    return p+elapsed(h)*v, v*np.exp(-h*np.log(2)/HALF_LIFE)


def ridge(x,y,w):
    gram=x.T@(w[:,None]*x)
    penalty=RIDGE*np.trace(gram)/len(gram)
    if penalty<=0:
        raise ValueError("No marker variation in a training condition")
    return np.linalg.solve(gram+penalty*np.eye(len(gram)),x.T@(w[:,None]*y))


def reference(d,cu,axes,panel):
    rows=np.flatnonzero((d["split"]=="train")&(d["background_id"]==cu))
    start=d["source_time_hours"][rows]
    np.testing.assert_array_equal(np.unique(start),[0.,24.,48.])
    np.testing.assert_allclose(d["elapsed_hours"][rows],24.)
    w=base.balance(start,d["group_id"][rows],d["trajectory_id"][rows])
    dx=d["target_rna"][rows].astype(float)-d["source_rna"][rows]
    full=np.column_stack((dx[:,axes],dx[:,panel]))
    daily=np.array([np.average(full[start==h],axis=0,weights=w[start==h]) for h in (0,24,48)])
    centered=full-daily[(start/24).astype(int)]
    _,sv,vt=np.linalg.svd(np.sqrt(w)[:,None]*centered[:,:len(axes)],full_matrices=False)
    rank=min(4,int(np.sum(sv>sv[0]*1e-9)))
    if not rank:
        raise ValueError("Empty residual RNA change basis")
    return dict(axes=axes,panel=panel,basis=vt[:rank],
                stages=np.vstack((np.zeros(len(axes)),np.cumsum(daily[:,:len(axes)],axis=0))),
                marker_daily=daily[:,len(axes):],edge_rows=rows,edge_weight=w,singular=sv)


def source_rows(q,d,study,split,ref):
    r=np.flatnonzero((q["study"]==study)&(q["split"]==split))
    edge,cut=q["source_edge"][r],q["cut_edge"][r]
    axes,panel=ref["axes"],ref["panel"]
    np.testing.assert_allclose(q["cut_hours"][r]-q["source_hours"][r],24.)
    np.testing.assert_array_equal(d["source_id"][edge],q["source_id"][r])
    np.testing.assert_array_equal(d["source_id"][cut],q["cut_id"][r])
    measured=q["nonmt_measured"][r]
    np.testing.assert_allclose(measured,d["source_rna"][np.ix_(cut,panel)])
    return dict(start=q["source_hours"][r],h=24*q["horizon"][r],origin=d["source_rna"][np.ix_(edge,axes)],
                cut_truth=d["source_rna"][np.ix_(cut,axes)],truth=q["truth"][np.ix_(r,axes)],
                marker0=d["source_rna"][np.ix_(edge,panel)],marker1=measured,mask=np.ones_like(measured,bool),
                source_id=q["source_id"][r],cut_id=q["cut_id"][r],end_id=q["target_id"][r],
                unit=q["group_id"][r],culture=q["group_id"][r],trajectory=q["trajectory_id"][r],rows=r)


def design(data,ref):
    start=(data["start"]/24).astype(int)
    n=(data["h"]/24).astype(int)
    np.testing.assert_array_equal(start*24,data["start"])
    np.testing.assert_array_equal(n*24,data["h"])
    change=data["marker1"].astype(float)-data["marker0"]
    x=np.where(data["mask"],change-ref["marker_daily"][start],0.)
    stage=ref["stages"]
    return x,stage[start+1]-stage[start],stage[start+1+n]-stage[start+1]


def fit(data,ref,use):
    x,prior,after=design(data,ref)
    basis=ref["basis"][:,use]
    decoder=np.linalg.pinv(basis)
    prefix=(data["cut_truth"][:,use]-data["origin"][:,use]-prior[:,use])@decoder
    suffix=(data["truth"][:,use]-data["cut_truth"][:,use]-after[:,use])@decoder
    first=np.unique(data["cut_id"],return_index=True)[1]
    w0=base.balance(data["start"][first],data["culture"][first],data["trajectory"][first])
    sd=np.sqrt(w0@(x[first]**2));sd[sd<1e-8]=1.
    x=x/sd
    schedules,tag=np.unique(np.column_stack((data["start"],data["h"])),axis=0,return_inverse=True)
    np.testing.assert_array_equal(schedules,[[0,24],[0,48],[24,24]])
    w=base.balance(tag,data["culture"],data["trajectory"])
    h=data["h"][:,None]
    model=dict(scale=sd,position=ridge(x[first],prefix[first],w0),velocity=ridge(x*elapsed(h),suffix,w),
               persistent=ridge(x*h/24,suffix,w),schedule=schedules,train_weight=w,cut_weight=w0,
               cut_train_rows=data["rows"][first],train_rows=data["rows"],gain_genes=ref["axes"][use])
    model["direct"]=np.asarray([ridge(x[tag==j],suffix[tag==j],w[tag==j]/w[tag==j].sum())
                                for j in range(len(schedules))])
    return model


def swap_cut(data):
    # Rotate physical cuts, not their future query rows. Both horizons thus receive the same donor velocity.
    _,ix,inv=np.unique(data["cut_id"],return_index=True,return_inverse=True)
    donor=np.full(len(ix),-1,int)
    same=np.column_stack((data["start"][ix],data["mask"][ix]))
    _,tag=np.unique(same,axis=0,return_inverse=True)
    for k in np.unique(tag):
        j=np.flatnonzero(tag==k)
        group=data["culture"][ix[j]]
        j=j[np.lexsort((data["cut_id"][ix[j]],group))]
        _,counts=np.unique(group,return_counts=True)
        other=np.roll(j,-int(max(counts)))
        ok=data["culture"][ix[other]]!=data["culture"][ix[j]]
        donor[j[ok]]=ix[other[ok]]
    return donor[inv]


def forecast(data,ref,model):
    x,pre,post=design(data,ref)
    x=x/model["scale"]
    h=data["h"]
    p=x@model["position"];v=x@model["velocity"]
    p1,v1=advance(p,v,h)
    pa,va=advance(p,v,h/2)
    pb,vb=advance(pa,va,h/2)
    np.testing.assert_allclose(p1,pb,atol=1e-12);np.testing.assert_allclose(v1,vb,atol=1e-12)
    _,first,inv=np.unique(data["cut_id"],return_index=True,return_inverse=True)
    for arr in (p,v):
        np.testing.assert_allclose(arr,arr[first][inv],atol=1e-12,rtol=0.)
    short=np.flatnonzero(h==24);long=np.flatnonzero(h==48)
    _,i,j=np.intersect1d(data["cut_id"][short],data["cut_id"][long],return_indices=True)
    continued,continued_v=advance(p1[short[i]],v1[short[i]],24.)
    np.testing.assert_allclose(continued,p1[long[j]],atol=1e-12)
    np.testing.assert_allclose(continued_v,v1[long[j]],atol=1e-12)
    cut=np.column_stack((p,v))
    donor=swap_cut(data)
    swapped=v[np.maximum(donor,0)].copy();swapped[donor<0]=np.nan
    age=h[:,None]/24
    direct=np.zeros_like(p);found=np.zeros(len(p),bool)
    for (start,span),reg in zip(model["schedule"],model["direct"]):
        z=(data["start"]==start)&(h==span)
        direct[z]=x[z]@reg
        found |= z
    if not found.all():
        raise ValueError("Direct comparator lacks support for at least one tested physical schedule")
    vel=dict(momentum=p1-p,held_velocity=v*age,persistent_refit=(x@model["persistent"])*age,
             zero_velocity=np.zeros_like(p),swap_velocity=elapsed(h[:,None])*swapped,direct=direct)
    base_cut=pre+p@ref["basis"]
    after={name:post+values@ref["basis"] for name,values in vel.items()}
    total={name:base_cut+values for name,values in after.items()}
    after.update(stage=post,zero=np.zeros_like(post));total.update(stage=pre+post,zero=np.zeros_like(post))
    return total,after,dict(cut_state=cut,end_state=np.column_stack((p1,v1)),swap_row=donor,marker_residual=x)


def external_rows(root,label,ref,nodes=None,genes=None):
    path=root/label
    e=load(path/"queries.npz",("source_id","cut_id","end_id","group","donor","start","horizon","truth",
                               "source_mask","endpoint_mask"))
    old=load(path/"nonmt"/"joint"/"A_to_B"/"predictions.npz",("persist_rna","observed_panel","panel_mask","horizon"))
    np.testing.assert_array_equal(e["horizon"],old["horizon"])
    axes,panel=ref["axes"],ref["panel"]
    mask=e["source_mask"][:,panel]&old["panel_mask"]
    origin=np.where(e["source_mask"][:,axes],old["persist_rna"][:,axes],np.nan)
    truth=np.where(e["endpoint_mask"][:,axes],e["truth"][:,axes],np.nan)
    # Full cut RNA is used ONLY by retrospective suffix scoring. Some cuts have no complete archived RNA.
    lookup={}
    for ids,values in ((e["source_id"],origin),(e["end_id"],truth)):
        for key,row in zip(ids,values):
            if key in lookup:
                np.testing.assert_allclose(row,lookup[key],equal_nan=True)
            lookup[key]=row
    cut=np.asarray([lookup.get(k,np.full(len(axes),np.nan)) for k in e["cut_id"]])
    if nodes is not None:
        n=load(nodes,("study","feature_names","node_id","hours","group_id","donor_id","observed","rna"))
        assert str(n["study"].item())==label
        np.testing.assert_array_equal(n["feature_names"],genes)
        index={k:i for i,k in enumerate(n["node_id"])}
        assert len(index)==len(n["node_id"]) and n["observed"].dtype==bool
        measured=np.broadcast_to(n["observed"],n["rna"].shape)
        eps=4*np.finfo(np.float32).eps
        # Original windows and independent node RNA may have been serialized at different precisions.
        for identity,hours,archive_mask,archive_value in (
                ("source_id",e["start"],e["source_mask"],origin),
                ("end_id",e["start"]+24*(1+e["horizon"]),e["endpoint_mask"],truth),
                ("cut_id",e["start"]+24,None,cut)):
            ix=np.array([index[k] for k in e[identity]])
            for key,expected in (("hours",hours),("group_id",e["group"]),("donor_id",e["donor"])):
                np.testing.assert_array_equal(n[key][ix],expected)
            if archive_mask is not None:
                np.testing.assert_array_equal(measured[ix],archive_mask)
            else:
                np.testing.assert_array_equal(measured[np.ix_(ix,panel)],old["panel_mask"])
            node_rna=np.where(measured[np.ix_(ix,axes)],n["rna"][np.ix_(ix,axes)],np.nan)
            seen=np.array([k in lookup for k in e[identity]])
            np.testing.assert_array_equal(np.isfinite(archive_value[seen]),np.isfinite(node_rna[seen]))
            np.testing.assert_allclose(archive_value[seen],node_rna[seen],rtol=eps,atol=eps,equal_nan=True)
            if identity=="cut_id":
                cut=node_rna
    return dict(start=e["start"],h=24*e["horizon"],origin=origin,truth=truth,cut_truth=cut,
                cut_missing_from_windows=np.array([k not in lookup for k in e["cut_id"]]),
                marker0=old["persist_rna"][:,panel],marker1=old["observed_panel"],mask=mask,
                source_id=e["source_id"],cut_id=e["cut_id"],end_id=e["end_id"],
                unit=e["donor"],culture=e["group"],trajectory=e["group"],rows=np.arange(len(mask)))


def metric(pred,actual,stage,data,ids):
    unit,culture,trajectory,start=(data[k][ids] for k in ("unit","culture","trajectory","start"))
    w=base.balance(unit,culture,trajectory)
    def mse(a,b,weight):
        return float(weight@np.mean((a-b)**2,axis=1))
    e=mse(pred,actual,w); stage_error=mse(stage,actual,w)
    stats=dict(rmse=float(np.sqrt(e)),mse=e,stage_mse=stage_error,
               gain_vs_stage=stage_error-e,rows=len(ids),cultures=len(set(culture)),units=len(set(unit)),
               unit_mse={str(k):mse(pred[unit==k],actual[unit==k],w[unit==k]/sum(w[unit==k])) for k in set(unit)})
    # First summarize each physical culture, then compare BETWEEN cultures within exactly the same schedule.
    numerator=denominator=0.;n_schedules=0
    for clock in np.unique(start):
        z=start==clock
        cultures=np.unique(culture[z])
        if len(cultures)<2:
            continue
        a,b,donors=[],[],[]
        for g in cultures:
            here=z&(culture==g);ww=w[here]/w[here].sum()
            a.append(ww@pred[here]);b.append(ww@actual[here]);donors.append(unit[here][0])
        a,b=np.asarray(a),np.asarray(b);cg=base.balance(np.asarray(donors),cultures)
        a-=cg@a;b-=cg@b
        numerator+=mse(a,b,cg);denominator+=mse(np.zeros_like(b),b,cg);n_schedules+=1
    stats["between_culture_r2"]=1-numerator/denominator if denominator else None
    stats["between_culture_mse"]=numerator/n_schedules if n_schedules else None
    stats["between_culture_null_mse"]=denominator/n_schedules if n_schedules else None
    return stats


def evaluate(path,data,ref,model,axes):
    # Only clocks, identities and sparse observations enter the forecasting function.
    measured={k:data[k] for k in ("start","h","marker0","marker1","mask","cut_id","culture")}
    total,after,state=forecast(measured,ref,model)
    path.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path/"predictions.npz",**data,**state,score_indices=ref["axes"][axes],
                        **{k+"_endpoint":data["origin"]+v for k,v in total.items()},
                        **{k+"_change":v for k,v in total.items()},**{k+"_suffix":v for k,v in after.items()})
    report={}
    common_origin=np.isin(data["cut_id"],data["cut_id"][data["h"]==48])
    for kind,preds,truth in (("origin_to_future",total,data["truth"]-data["origin"]),
                             ("cut_to_future",after,data["truth"]-data["cut_truth"])):
        for h in np.unique(data["h"]):
            for name,mask in (("all",np.ones(len(truth),bool)),("matched_cut",common_origin)):
                paired=mask&(data["h"]==h)&data["mask"].any(axis=1)&np.isfinite(truth[:,axes]).all(axis=1)
                for cover,sel in (("all",paired),("swappable",paired&(state["swap_row"]>=0))):
                    ids=np.flatnonzero(sel)
                    if not len(ids):
                        continue
                    methods={}
                    for method,y in preds.items():
                        if method=="swap_velocity" and cover!="swappable":
                            continue
                        methods[method]=metric(y[np.ix_(ids,axes)],truth[np.ix_(ids,axes)],
                                               preds["stage"][np.ix_(ids,axes)],data,ids)
                    report[f"{kind}/{int(h)}h/{name}/{cover}"]=methods
    return dict(markers_by_row=data["mask"].sum(axis=1).tolist(),score_genes=len(axes),
                cuts_missing_full_rna=int(np.sum(~np.isfinite(data["cut_truth"][:,axes]).all(axis=1))),metrics=report)


def main(args):
    q=load(args.future/"queries.npz",("source_edge","cut_edge","source_id","cut_id","target_id","split","study","studies",
        "source_hours","cut_hours","horizon","nonmt_measured","nonmt_panel_indices","feature_names","support",
        "group_id","trajectory_id","truth","gene_half"))
    manifest=json.loads((args.future/"summary.json").read_text())
    assert base.file_hash(args.edges)==manifest["edge_hash"]
    d=load(args.edges,("source_id","split","background_id","source_time_hours","elapsed_hours","feature_names",
                      "source_rna","target_rna","group_id","trajectory_id"))
    np.testing.assert_array_equal(q["feature_names"],d["feature_names"])
    cu=np.flatnonzero(q["studies"]=="Cuomo").item()
    axes=np.flatnonzero(q["support"][cu]&(q["gene_half"]>=0))
    ref=reference(d,"Cuomo",axes,q["nonmt_panel_indices"])
    tr=source_rows(q,d,cu,"train",ref)
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/"reference.npz",**ref,feature_names=q["feature_names"])
    models=[]
    for half,label in enumerate(LABELS):
        model=fit(tr,ref,q["gene_half"][axes]==half);models.append(model)
        np.savez_compressed(args.out/(label+"_weights.npz"),**model)
    sets={k:source_rows(q,d,cu,split,ref) for k,split in (("Cuomo_val","val"),("Cuomo_test","test"))}
    sets.update({k:external_rows(args.external,k,ref,args.nodes if k=="Blake_GSE98411" else None,q["feature_names"])
                 for k in SOURCES})
    measured=np.logical_and.reduce([np.isfinite(z["truth"]).all(0)&np.isfinite(z["origin"]).all(0) for z in sets.values()])
    blake=sets["Blake_GSE98411"]
    assert measured.any() and np.isfinite(blake["cut_truth"][:,measured]).all() and blake["mask"].any(axis=1).all()
    times,counts=np.unique(blake["h"],return_counts=True)
    np.testing.assert_array_equal(times,[24,48]);np.testing.assert_array_equal(counts,[15,7])
    available=np.logical_and.reduce([z["mask"].all(0) for z in sets.values()])
    for k in list(sets):
        data=sets[k]
        same=data["mask"]&available
        if not np.array_equal(same,data["mask"]):
            sets[k+"_common_panel"]={**data,"mask":same}
    summary=dict(edge_sha=manifest["edge_hash"],query_sha=base.file_hash(args.future/"queries.npz"),
                 external_manifest_sha=base.file_hash(args.external/"summary.json"),blake_nodes_sha=base.file_hash(args.nodes),
                 blake_suffix_windows={str(h):int(n) for h,n in zip(times,counts)},
                 blake_cut_ids_added=np.unique(blake["cut_id"][blake["cut_missing_from_windows"]]).tolist(),
                 half_life_hours=HALF_LIFE,
                 rank=len(ref["basis"]),panel_ids=q["feature_names"][ref["panel"]].tolist(),
                 common_panel=q["feature_names"][ref["panel"][available]].tolist(),sets={})
    for name,data in sets.items():
        summary["sets"][name]={}
        for half,label in enumerate(LABELS):
            ix=np.flatnonzero(measured&(q["gene_half"][axes]==1-half))
            summary["sets"][name][label]=evaluate(args.out/name/label,data,ref,models[half],ix)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("edges","future","external","nodes","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    main(parser.parse_args())
