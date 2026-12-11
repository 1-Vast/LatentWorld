"""Audit frozen RNA velocity archives without fitting a model or importing the experiment."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


def load(path,keys=None):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in (f.files if keys is None else keys.split())}


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    return h.hexdigest()


eq=np.testing.assert_array_equal
def near(a,b,atol=2e-8):
    np.testing.assert_allclose(a,b,atol=atol,rtol=3e-7,equal_nan=True)


def weights(*columns):
    keys=list(zip(*columns)); leaves=Counter(keys);children=defaultdict(set)
    for k in leaves:
        for n in range(len(k)):
            children[k[:n]].add(k[n])
    return np.array([1/(leaves[k]*np.prod([len(children[k[:n]]) for n in range(len(k))])) for k in keys])


def training(d,q,ref,w,half):
    cu=np.flatnonzero(q["studies"]=="Cuomo").item()
    edge=np.flatnonzero((d["split"]=="train")&(d["background_id"]=="Cuomo"))
    eq(ref["edge_rows"],edge)
    ax=ref["axes"];panel=ref["panel"];B=ref["basis"]
    eq(ax,np.flatnonzero(q["support"][cu]&(q["gene_half"]>=0)));eq(panel,q["nonmt_panel_indices"])
    eq(np.intersect1d(ax,panel),[]);assert 1<=len(B)<=4
    t=d["source_time_hours"][edge]
    we=weights(t,d["group_id"][edge],d["trajectory_id"][edge]);near(we,ref["edge_weight"])
    ids=np.r_[ax,panel]
    change=d["target_rna"][np.ix_(edge,ids)].astype(float)-d["source_rna"][np.ix_(edge,ids)]
    daily=np.vstack([np.average(change[t==day],axis=0,weights=we[t==day]) for day in (0,24,48)])
    near(daily[:,:len(ax)],np.diff(ref["stages"],axis=0));near(daily[:,len(ax):],ref["marker_daily"])
    data=np.sqrt(we[:,None])*(change[:,:len(ax)]-daily[(t/24).astype(int),:len(ax)])
    near(B@B.T,np.eye(len(B)))
    eig=np.linalg.eigvalsh(data@data.T)[::-1][:len(B)]
    near((B@data.T)@data,eig[:,None]*B)
    rows=np.flatnonzero((q["study"]==cu)&(q["split"]=="train"));eq(rows,w["train_rows"])
    group=q["group_id"][rows];traj=q["trajectory_id"][rows]
    assert not set(group)&set(q["group_id"][(q["study"]==cu)&(q["split"]!="train")])
    start=q["source_hours"][rows];h=q["horizon"][rows];day=(start/24).astype(int)
    schedules,tag=np.unique(np.c_[start,h*24],axis=0,return_inverse=True);eq(schedules,w["schedule"])
    _,first=np.unique(q["cut_id"][rows],return_index=True);eq(rows[first],w["cut_train_rows"])
    wt=weights(tag,group,traj);wc=weights(start[first],group[first],traj[first])
    near(wt,w["train_weight"]);near(wc,w["cut_weight"])
    use=q["gene_half"][ax]==half;genes=ax[use];eq(genes,w["gain_genes"])
    a,b,e=(q[k][rows] for k in ("source_edge","cut_edge","target_edge"))
    for edge_ids in (a,b,e):
        assert np.all(np.isin(edge_ids,edge))
    mark=d["source_rna"][np.ix_(b,panel)].astype(float)-d["source_rna"][np.ix_(a,panel)]
    x=mark-ref["marker_daily"][day]
    sd=np.sqrt(wc@(x[first]**2));sd[sd<1e-8]=1.;near(sd,w["scale"]);x=x/sd
    start_y=d["source_rna"][np.ix_(a,genes)];cut=d["source_rna"][np.ix_(b,genes)]
    truth=d["target_rna"][np.ix_(e,genes)];near(truth,q["truth"][np.ix_(rows,genes)])
    stage=ref["stages"][:,use];U=B[:,use];project=U.T@np.linalg.inv(U@U.T)
    prefix=(cut-start_y-(stage[day+1]-stage[day]))@project
    suffix=(truth-cut-(stage[day+1+h]-stage[day+1]))@project
    def stationary(x,y,weight,coef):
        gram=x.T@(weight[:,None]*x)
        near(x.T@(weight[:,None]*(x@coef-y))+.1*np.trace(gram)/len(gram)*coef,0.)
    stationary(x[first],prefix[first],wc,w["position"])
    stationary(x*((1.-.5**h)/np.log(2))[:,None],suffix,wt,w["velocity"])
    stationary(x*h[:,None],suffix,wt,w["persistent"])
    for j,coef in enumerate(w["direct"]):
        z=tag==j;stationary(x[z],suffix[z],wt[z]/wt[z].sum(),coef)


def outcomes(label,p,d,q,n,ref):
    ax=ref["axes"];panel=ref["panel"];is_restricted=label.endswith("_common_panel")
    if label.startswith("Cuomo"):
        split="val" if label.startswith("Cuomo_val") else "test"
        rows=np.flatnonzero((q["studies"][q["study"]]=="Cuomo")&(q["split"]==split));eq(rows,p["rows"])
        a,b,e=(q[k][rows] for k in ("source_edge","cut_edge","target_edge"))
        for field,original,edges,ids in (("origin","source_rna",a,ax),("cut_truth","source_rna",b,ax),
                ("truth","target_rna",e,ax),("marker0","source_rna",a,panel),("marker1","source_rna",b,panel)):
            near(p[field],d[original][np.ix_(edges,ids)])
        for field,k in (("source_id","source_id"),("cut_id","cut_id"),("end_id","target_id"),("culture","group_id"),
                        ("unit","group_id"),("trajectory","trajectory_id"),("start","source_hours")):
            eq(p[field],q[k][rows])
        eq(p["h"],q["horizon"][rows]*24)
    elif label=="Blake_GSE98411":
        idx={k:i for i,k in enumerate(n["node_id"])};assert len(idx)==len(n["node_id"])
        seen=np.broadcast_to(n["observed"],n["rna"].shape)
        for field,k,clock in (("origin","source_id",p["start"]),("cut_truth","cut_id",p["start"]+24),
                              ("truth","end_id",p["start"]+24+p["h"])):
            j=np.array([idx[g] for g in p[k]])
            eq(n["hours"][j],clock);eq(n["group_id"][j],p["culture"]);eq(n["donor_id"][j],p["unit"])
            near(p[field],np.where(seen[np.ix_(j,ax)],n["rna"][np.ix_(j,ax)],np.nan),6e-7)
            if field!="truth":
                near(p["marker0" if field=="origin" else "marker1"],
                     np.where(seen[np.ix_(j,panel)],n["rna"][np.ix_(j,panel)],np.nan),6e-7)
        eq(np.unique(p["h"],return_counts=True)[1],[15,7]);assert "H1B_D2" in p["cut_id"]
    else:
        assert label.startswith("HUES8")
        lookup={}
        for key,val in (("source_id","origin"),("end_id","truth"),("cut_id","cut_truth")):
            for i,row in zip(p[key],p[val]):
                if key=="cut_id" or i in lookup:
                    near(lookup[i],row)
                lookup[i]=row
    if not is_restricted:
        eq(p["mask"],np.isfinite(p["marker0"])&np.isfinite(p["marker1"]))


def replay(p,ref,w):
    day=(p["start"]/24).astype(int);days=(p["h"]/24).astype(int)
    x=np.where(p["mask"],p["marker1"].astype(float)-p["marker0"]-ref["marker_daily"][day],0.)/w["scale"]
    near(p["marker_residual"],x)
    a=x@w["position"];v=x@w["velocity"];r=.5**days[:,None];length=(1-r)/np.log(2.)
    near(p["cut_state"],np.c_[a,v]);near(p["end_state"],np.c_[a+length*v,r*v])
    pairs=0
    for k in np.unique(p["cut_id"]):
        j=np.flatnonzero(p["cut_id"]==k)
        if len(j)>1:
            i,l=j[np.argsort(days[j])];eq(days[[i,l]],[1,2]);eq(p["source_id"][i],p["source_id"][l])
            near(p["cut_state"][i],p["cut_state"][l])
            eq(p["swap_row"][i],p["swap_row"][l])
            z,u=np.split(p["end_state"][i],2);near(np.r_[z+.5*u/np.log(2.),u/2],p["end_state"][l]);pairs+=1
    donor=p["swap_row"];ok=donor>=0
    assert np.all(p["culture"][ok]!=p["culture"][donor[ok]])
    eq(day[ok],day[donor[ok]]);eq(p["mask"][ok],p["mask"][donor[ok]])
    swapped=v[donor].copy();swapped[~ok]=np.nan
    direct=np.full_like(a,np.nan)
    for (t,h),K in zip(w["schedule"],w["direct"]):
        j=(p["start"]==t)&(p["h"]==h);direct[j]=x[j]@K
    assert np.isfinite(direct).all()
    stage=ref["stages"];pre=stage[day+1]-stage[day];post=stage[day+1+days]-stage[day+1];B=ref["basis"]
    for method,delta in dict(momentum=v*length,held_velocity=v*days[:,None],persistent_refit=x@w["persistent"]*days[:,None],
            swap_velocity=swapped*length,zero_velocity=v*0,direct=direct,stage=None,zero=None).items():
        suffix=post if method=="stage" else (post*0 if method=="zero" else post+delta@B)
        total=pre+post if method=="stage" else (post*0 if method=="zero" else pre+a@B+suffix)
        near(p[method+"_suffix"],suffix);near(p[method+"_change"],total);near(p[method+"_endpoint"],p["origin"]+total)
    return pairs


def scores(p,idx,truth,pred):
    unit,culture,traj,day=(p[k][idx] for k in ("unit","culture","trajectory","start"))
    w=weights(unit,culture,traj)
    rmse=float(np.sqrt(w@np.mean((truth-pred)**2,axis=1)))
    num=den=0.
    for t in np.unique(day):
        groups=np.unique(culture[day==t])
        if len(groups)<2:continue
        ds=[];err=[];actual=[]
        for g in groups:
            j=(day==t)&(culture==g);ds.append(unit[j][0])
            err.append(np.average((pred-truth)[j],axis=0,weights=w[j]))
            actual.append(np.average(truth[j],axis=0,weights=w[j]))
        cw=weights(ds,groups)
        def variance(v):
            arr=np.array(v);return cw@np.mean((arr-cw@arr)**2,axis=1)
        num+=variance(err);den+=variance(actual)
    return rmse,(float(1-num/den) if den else None)


def metrics(p,ref,report):
    cols=np.searchsorted(ref["axes"],p["score_indices"]);eq(ref["axes"][cols],p["score_indices"])
    checks=0;primary={}
    for key,stored in report["metrics"].items():
        kind,h,matched,cover=key.split("/")
        actual=p["truth"]-(p["cut_truth"] if kind=="cut_to_future" else p["origin"])
        selected=(p["h"]==int(h[:-1]))&p["mask"].any(1)&np.isfinite(actual[:,cols]).all(1)
        if matched=="matched_cut": selected &= np.isin(p["cut_id"],p["cut_id"][p["h"]==48])
        if cover=="swappable": selected &= p["swap_row"]>=0
        idx=np.flatnonzero(selected)
        if matched==cover=="all":primary[key]={}
        for method,result in stored.items():
            assert len(idx)==result["rows"]
            y=p[method+("_suffix" if kind=="cut_to_future" else "_change")]
            rmse,r2=scores(p,idx,actual[np.ix_(idx,cols)],y[np.ix_(idx,cols)])
            near(rmse,result["rmse"])
            if r2 is None:assert result["between_culture_r2"] is None
            else:near(r2,result["between_culture_r2"])
            if key in primary:primary[key][method]=[rmse,r2]
            checks+=1
    required={f"{task}/{h}h/all/all" for task in ("origin_to_future","cut_to_future") for h in (24,48)}
    assert set(primary)==required
    for row in primary.values():
        assert set(row)=={"momentum","zero_velocity","held_velocity","persistent_refit","direct","stage","zero"}
    return dict(metric_rows=checks,primary_rmse_and_between_culture_r2=primary)


def main(a):
    s=json.loads((a.run/"summary.json").read_text())
    for file,key in ((a.edges,"edge_sha"),(a.nodes,"blake_nodes_sha"),(a.future/"queries.npz","query_sha")):
        assert sha(file)==s[key]
    q=load(a.future/"queries.npz","source_edge cut_edge target_edge study studies split group_id trajectory_id source_id cut_id target_id source_hours horizon support gene_half feature_names nonmt_panel_indices truth")
    d=load(a.edges,"background_id split source_time_hours group_id trajectory_id source_rna target_rna feature_names")
    n=load(a.nodes,"study feature_names node_id donor_id group_id hours observed rna")
    ref=load(a.run/"reference.npz")
    eq(n["study"].item(),"Blake_GSE98411")
    for data in (n,d,ref):eq(data["feature_names"],q["feature_names"])
    assert s["blake_suffix_windows"]=={"24":15,"48":7} and s["blake_cut_ids_added"]==["H1B_D2"]
    complete=np.ones(len(ref["axes"]),bool);common=np.ones(len(ref["panel"]),bool)
    for name in ("Cuomo_val","Cuomo_test","HUES8","Blake_GSE98411"):
        loc=load(a.run/name/"A_to_B"/"predictions.npz","origin truth mask")
        complete&=np.isfinite(loc["origin"]).all(0)&np.isfinite(loc["truth"]).all(0)
        common&=loc["mask"].all(0)
    eq(q["feature_names"][ref["panel"][common]],s["common_panel"])
    checked={}
    for half,dirn in enumerate(("A_to_B","B_to_A")):
        w=load(a.run/(dirn+"_weights.npz"));training(d,q,ref,w,half)
        for cohort,info in s["sets"].items():
            p=load(a.run/cohort/dirn/"predictions.npz")
            eq(p["score_indices"],ref["axes"][complete&(q["gene_half"][ref["axes"]]==1-half)])
            assert len(set(w["gain_genes"])&set(p["score_indices"]))==0
            if cohort.endswith("_common_panel"):
                eq(p["mask"],(np.isfinite(p["marker0"])&np.isfinite(p["marker1"]))&common)
            outcomes(cohort,p,d,q,n,ref);pairs=replay(p,ref,w)
            assert pairs>0
            if cohort=="Blake_GSE98411":
                for h,size in ((24,15),(48,7)):
                    assert info[dirn]["metrics"][f"cut_to_future/{h}h/all/all"]["momentum"]["rows"]==size
            record=metrics(p,ref,info[dirn]);record["real_paired_cuts"]=pairs
            checked[cohort+"/"+dirn]=record
    assert all(k in s["sets"] for k in ("Cuomo_test","HUES8","Blake_GSE98411"))
    output=dict(verified=True,summary_sha=sha(a.run/"summary.json"),script_sha=sha(Path(__file__)),checks=checked,
        scope="Restricted-input replay reproduces saved predictions. Cuomo training rows, gene half and ridge normal equations agree with source data. Source directions and stage means used all supported source training output genes. Blake nodes independently verified. HUES8 measured readouts cross-checked within archives only. The archives do not establish historical access controls or original raw sequencing provenance.")
    (a.run/"verification.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("run","future","edges","nodes"):cli.add_argument("--"+k,type=Path,required=True)
    main(cli.parse_args())
