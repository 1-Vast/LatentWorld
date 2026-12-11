"""Learn one RNA-panel innovation gain through a frozen population flow and its future readout."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import capacity as core
import rna_flow as base


ALPHA = .1
MODES = ("joint","short_only")
PANELS = ("original","nonmt")


def subset(path, keys):
    with np.load(path,allow_pickle=False) as f:
        return {k:f[k] for k in keys}


def make_queries(d,c,w,excluded):
    first,last = c["first"],c["last"]
    study = np.searchsorted(w["studies"],d["background_id"])
    unit = w["time_unit"][study]
    t,h = d["source_time_hours"]/unit,d["elapsed_hours"]/unit
    field = {k:w["predict4_field_"+k] for k in ("mean","scale","coef","bias")}
    A = field["coef"][:8]/field["scale"][:8,None]
    eye = np.eye(8)
    def matrix(edge):
        step = h[edge]*A/4
        return np.linalg.matrix_power(eye+step+step@step/2,4)
    def advance(z,edge):
        return core.advance(field,z[None],t[[edge]],h[[edge]],study[[edge]],len(w["studies"]),False)[0]

    following = {(a,b):k for k,(a,b) in enumerate(zip(d["trajectory_id"],d["source_id"]))}
    if len(following)!=len(study):
        raise ValueError("Repeated source within a trajectory")
    parents,targets,horizons,states,transitions = [],[],[],[],[]
    for p,edge in enumerate(last):
        z = c["predict4_mid_z"][p]
        transform = eye.copy()
        for horizon in (1,2):
            z = advance(z,edge)
            transform = transform@matrix(edge)
            parents.append(p);targets.append(edge);horizons.append(horizon)
            states.append(z);transitions.append(transform)
            if horizon==1:
                np.testing.assert_allclose(z,c["predict4_open_z"][p],atol=1e-10)
            nxt = following.get((d["trajectory_id"][edge],d["target_id"][edge]))
            if nxt is None:
                break
            for key in ("group_id","split","background_id","source_canonical_donor_id"):
                np.testing.assert_array_equal(d[key][edge],d[key][nxt])
            np.testing.assert_allclose(t[edge]+h[edge],t[nxt],atol=1e-8)
            edge = nxt
    p,e,k = np.array(parents),np.array(targets),np.array(horizons)
    source,cut = first[p],last[p]
    s = study[source]
    stage = w["stage_index"]
    end_stage = stage[len(study)+e]
    z = np.asarray(states)
    read = w["predict4_reader_slope"]
    open_y = z@read+w["predict4_reader_bias"]+w["rna_reference"][end_stage]
    truth = np.where(w["support"][s],d["target_rna"][e],np.nan)
    open_y = np.where(w["support"][s],open_y,np.nan)
    np.testing.assert_allclose(open_y[k==1],c["predict4_open_rna"],equal_nan=True,atol=1e-10)
    genes = d["feature_names"].astype(str)
    order = sorted(set(range(len(genes)))-set(map(int,excluded)),
                   key=lambda j:(hashlib.sha256(genes[j].encode("utf8")).digest(),genes[j]))
    half = np.full(len(genes),-1,int);half[order] = np.arange(len(order))%2
    end_hour = d["source_time_hours"][e]+d["elapsed_hours"][e]
    q=dict(query_parent=p,target_edge=e,source_edge=source,cut_edge=cut,horizon=k,open_z=z,open_rna=open_y,
           truth=truth,transition=np.asarray(transitions),reader_slope=read,study=s,studies=w["studies"],
           cut_hours=d["source_time_hours"][cut],target_hours=end_hour,hours_after_cut=end_hour-d["source_time_hours"][cut],
           source_hours=d["source_time_hours"][source],split=d["split"][source],group_id=d["group_id"][source],
           trajectory_id=d["trajectory_id"][source],donor_id=d["source_canonical_donor_id"][source],
           source_id=d["source_id"][source],cut_id=d["source_id"][cut],target_id=d["target_id"][e],
           mid_z=c["predict4_mid_z"][p],true_mid_z=c["predict4_true_mid_z"][p],
           source_z=c["predict4_source_z"][p],support=w["support"],gene_half=half,feature_names=genes)
    return q


def weights(q,rows):
    return base.balance(*(q[k][rows] for k in ("study","group_id","trajectory_id","query_parent","horizon")))


def eligible(q,mode):
    ok = q["split"]=="train"
    if mode=="short_only":
        # Remove D3 also where it could enter as a one-step label from a different origin.
        ok &= (q["horizon"]==1)&~((q["studies"][q["study"]]=="Cuomo")&(q["target_hours"]>=72.))
    return np.flatnonzero(ok)


def fit_operator(x, residual, groups, transforms, axes, rows, wt):
    """Solve vec(K) normal equations. Each query receives equal weight per eligible gene."""
    n,p = x.shape[1],transforms[0].shape[0]
    normal = np.zeros((n*p,n*p)); rhs = np.zeros((n,p))
    for g in np.unique(groups[rows]):
        local = groups[rows]==g
        ix = rows[local]; w = wt[local]
        m,columns = transforms[g],axes[g]
        b = m[:,columns]; y = residual[np.ix_(ix,columns)]
        xx = x[ix]
        normal += np.kron(xx.T@(w[:,None]*xx), b@b.T/len(columns))
        rhs += xx.T@(w[:,None]*(y@b.T))/len(columns)
    penalty = ALPHA*float(np.trace(normal))/len(normal)
    if not np.isfinite(penalty) or penalty<=0:
        raise ValueError("Insufficient training curvature")
    result = np.linalg.solve(normal+penalty*np.eye(len(normal)),rhs.ravel()).reshape(n,p)
    np.testing.assert_allclose((normal+penalty*np.eye(len(normal)))@result.ravel(),rhs.ravel(),rtol=1e-7,atol=1e-9)
    return result,penalty


def map_rows(x,m):
    return np.einsum("ni,nij->nj",x,m)


def groups_for(q,half):
    tag = np.column_stack((q["study"],q["cut_hours"],q["target_hours"],q["horizon"]))
    _,first,groups = np.unique(tag,axis=0,return_index=True,return_inverse=True)
    axes = [np.flatnonzero(q["support"][q["study"][i]]&(q["gene_half"]==half)) for i in first]
    J = q["transition"]
    np.testing.assert_allclose(J,J[first][groups],atol=1e-12)
    D = q["reader_slope"]
    return groups,axes,[J[i]@D for i in first],[D for i in first]


def native_features(q,d,w,x,rows,wt,save):
    # Compress wide features to their exact TRAIN rowspace. Only train features
    # determine the SVD, block centering, variance and numerical rank.
    i = q["source_edge"]
    axes = np.flatnonzero(q["support"].any(axis=0))
    ref = w["rna_reference"][np.ix_(w["stage_index"][i],axes)]
    raw = np.where(q["support"][np.ix_(q["study"],axes)],d["source_rna"][np.ix_(i,axes)]-ref,0.)
    clock = np.column_stack((q["study"],q["source_hours"]/24,q["cut_hours"]/24,q["hours_after_cut"]/24,q["horizon"]))
    span=q["hours_after_cut"]/w["time_unit"][q["study"]]-1.
    blocks = [raw,d["source_z"][i],x,clock,x*span[:,None]]
    features = []
    for k,b in enumerate(blocks):
        mu = wt@b[rows]
        sd = np.sqrt(wt@((b[rows]-mu)**2)); sd[sd<1e-8]=1.
        scale = sd*np.sqrt(len(blocks)*b.shape[1])
        features.append((b-mu)/scale)
        save[f"native_mean{k}"],save[f"native_scale{k}"] = mu,scale
    f = np.column_stack(features)
    _,s,vt = np.linalg.svd(np.sqrt(wt)[:,None]*f[rows],full_matrices=False)
    v=vt[s>s[0]*1e-9].T
    save.update(native_axes=axes,native_feature_basis=v,native_singular=s)
    return f@v


def score(q,pred,half):
    report = {}
    for a,study in enumerate(q["studies"]):
        ax = np.flatnonzero(q["support"][a]&(q["gene_half"]==half))
        for split in ("val","test"):
            far_parents=q["query_parent"][q["horizon"]==2]
            matched=np.isin(q["query_parent"],far_parents)&(q["horizon"]==1)
            for label,candidate in (("h1",q["horizon"]==1),("h2",q["horizon"]==2),("h1_same_as_h2",matched)):
                ids = np.flatnonzero((q["study"]==a)&(q["split"]==split)&candidate)
                if not len(ids):
                    continue
                m = {}
                for method,values in pred.items():
                    err = values[np.ix_(ids,ax)]-q["truth"][np.ix_(ids,ax)]
                    ok=np.isfinite(err).all(axis=1)
                    if not ok.any():
                        continue
                    ix=ids[ok]; e=err[ok]; w=weights(q,ix)
                    rm=np.sqrt(np.mean(e**2,axis=1)); by={}
                    for group in np.unique(q["group_id"][ix]):
                        same=q["group_id"][ix]==group
                        by[str(group)]=float(w[same]@rm[same]/w[same].sum())
                    _,tag=np.unique(np.column_stack((q["cut_hours"][ix],q["target_hours"][ix])),axis=0,return_inverse=True)
                    ce=core.remove_stratum_mean(e,tag,w)
                    cy=core.remove_stratum_mean(q["truth"][np.ix_(ix,ax)],tag,w)
                    null=float(w@np.mean(cy**2,axis=1))
                    m[method]=dict(rmse=float(w@rm),mse=float(w@np.mean(e**2,axis=1)),by_pool=by,
                                   within_r2=1-float(w@np.mean(ce**2,axis=1))/null if null>0 else None,rows=len(ix))
                report[f"{study}/{split}/{label}"]=m
    return report


def train(q,d,w,panel,mode,half,folder):
    rows=eligible(q,mode); wt=weights(q,rows); parent=q["query_parent"]
    obs=panel["measured_panel"]; forecast=panel["forecast_panel"]; donor=panel["donor_window"]
    innovation=(obs-forecast)[parent]
    scale=np.sqrt(wt@(innovation[rows]**2));scale[scale<1e-8]=1.
    x=innovation/scale
    wrong=(obs[donor]-forecast)[parent]/scale;wrong[donor[parent]<0]=np.nan
    groups,axes,flow_maps,end_maps=groups_for(q,half)
    D=q["reader_slope"]; J=q["transition"]; open_y=q["open_rna"]
    # Only the fit-axis columns are consumed by fit_operator.
    residual=q["truth"]-open_y
    save=dict(train_rows=rows,train_weight=wt,x_scale=scale,panel_indices=panel["panel_indices"],alpha_ratio=np.array(ALPHA))
    pred={"open":open_y}; states={}
    def register(name,delta,propagate):
        dz=map_rows(delta,J) if propagate else delta
        pred[name]=open_y+dz@D
        states[name+("_delta_mid" if propagate else "_delta_end")]=delta
    zero_groups=np.zeros(len(x),int); eye=[np.eye(8)]; eight=[np.arange(8)]
    state,lm=fit_operator(x,q["true_mid_z"]-q["mid_z"],zero_groups,eye,eight,rows,wt)
    save.update(state_K=state,state_penalty=np.array(lm))
    register("state",x@state,True)
    # A constant reference transition absorbs the change in coefficient metric
    # that would remain even with just one invertible matrix at every horizon.
    refJ=np.einsum("n,nij->ij",wt,J[rows])
    save["reference_transition"]=refJ
    fixed=[refJ@D for _ in end_maps]
    for name,operators,propagate in (("future",flow_maps,True),("end",end_maps,False),("fixed",fixed,False)):
        K,lm=fit_operator(x,residual,groups,operators,axes,rows,wt)
        save[name+"_K"]=K; save[name+"_penalty"]=np.array(lm)
        register(name,x@K@refJ if name=="fixed" else x@K,propagate)
        if name=="future":
            register("swap",wrong@K,True)
            common=np.empty_like(x)
            for stud,hour in np.unique(np.column_stack((q["study"],q["cut_hours"])),axis=0):
                select=(q["study"]==stud)&(q["cut_hours"]==hour)
                use=select[rows]
                if not use.any():
                    use=q["study"][rows]==stud
                common[select]=(wt[use]/wt[use].sum())@x[rows[use]]
            register("stage",common@K,True)
            field={k:w["predict4_field_"+k] for k in ("mean","scale","coef","bias")}
            def roll(z,edges,s):
                unit=w["time_unit"][s]
                return core.advance(field,z,d["source_time_hours"][edges]/unit,d["elapsed_hours"][edges]/unit,
                                    s,len(q["studies"]),False)
            corrected=q["mid_z"]+states["future_delta_mid"]
            end=roll(corrected,q["cut_edge"],q["study"])
            two=q["horizon"]==2
            if two.any():
                end[two]=roll(end[two],q["target_edge"][two],q["study"][two])
            np.testing.assert_allclose(end,q["open_z"]+map_rows(states["future_delta_mid"],J),rtol=1e-9,atol=1e-9)
            states.update(future_updated_mid_z=corrected,future_rollout_end_z=end)
            for key in np.unique(parent):
                selected=parent==key
                np.testing.assert_array_equal(states["future_delta_mid"][selected],
                        np.broadcast_to(states["future_delta_mid"][selected][0],(selected.sum(),8)))
    register("restart",q["true_mid_z"]-q["mid_z"],True)
    span=q["hours_after_cut"]/w["time_unit"][q["study"]]-1.
    time_x=np.column_stack((x,x*span[:,None]))
    kt,lm=fit_operator(time_x,residual,groups,end_maps,axes,rows,wt)
    save.update(time_direct_K=kt,time_direct_penalty=np.array(lm))
    register("time_direct",time_x@kt,False)
    # A recurrence-free native-input control with the SAME future-fit gene
    # restriction. Known clocks and the full shared RNA/neural source are available.
    wide=native_features(q,d,w,x,rows,wt,save)
    kn,lm=fit_operator(wide,residual,groups,end_maps,axes,rows,wt)
    save.update(native_K=kn,native_penalty=np.array(lm))
    register("native",wide@kn,False)
    # All-target residual reference: supervised on the score genes as well;
    # label privilege is explicit. Bound rank by the eight innovation inputs.
    direct=np.full_like(open_y,np.nan)
    for a in range(len(q["studies"])):
        fit=rows[q["study"][rows]==a]
        ix=np.flatnonzero(q["study"]==a); ax=np.flatnonzero(q["support"][a])
        ww=weights(q,fit); xx=x[fit]
        gram=xx.T@(ww[:,None]*xx); lam=ALPHA*np.trace(gram)/len(gram)
        coef=np.linalg.solve(gram+lam*np.eye(len(gram)),xx.T@(ww[:,None]*residual[np.ix_(fit,ax)]))
        direct[np.ix_(ix,ax)]=open_y[np.ix_(ix,ax)]+x[ix]@coef
        save[f"residual_all_s{a}"]=coef
    pred["residual_all"]=direct
    archive=np.full_like(open_y,np.nan); one=q["horizon"]==1
    archive[one]=panel["direct8_rna"][parent[one]];pred["archived_native_all"]=archive
    folder.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(folder/"weights.npz",**save)
    np.savez_compressed(folder/"predictions.npz",**states,**{k+"_rna":v for k,v in pred.items()})
    return score(q,pred,1-half)


def main(args):
    c=subset(args.capacity/"predictions.npz",("first","last","predict4_mid_z","predict4_true_mid_z","predict4_source_z",
                                            "predict4_open_z","predict4_open_rna"))
    keys=("time_unit","studies","support","stage_index","rna_reference","predict4_reader_slope","predict4_reader_bias",
          "predict4_field_mean","predict4_field_scale","predict4_field_bias","predict4_field_coef")
    w=subset(args.capacity/"weights.npz",keys)
    d=subset(args.edges,("trajectory_id","group_id","source_canonical_donor_id","source_id","target_id","source_z",
                         "source_rna","target_rna","source_time_hours","elapsed_hours","background_id","split","feature_names"))
    check=json.loads((args.capacity/"summary.json").read_text())
    if base.file_hash(args.edges)!=check["edge_features_hash"]:
        raise ValueError("Temporal archive differs from the frozen capacity fit")
    panels={k:subset(args.panel_control/k/"predictions.npz",("first","last","panel_indices","measured_panel","forecast_panel",
                                                             "donor_window","direct8_rna")) for k in PANELS}
    for k,v in panels.items():
        np.testing.assert_array_equal(v["first"],c["first"]);np.testing.assert_array_equal(v["last"],c["last"])
    exclude=np.union1d(panels["original"]["panel_indices"],panels["nonmt"]["panel_indices"])
    if len(exclude)!=16:
        raise ValueError("Expected disjoint eight-gene observation panels")
    q=make_queries(d,c,w,exclude)
    for name,v in panels.items():
        q[name+"_panel_indices"]=v["panel_indices"]
        q[name+"_measured"]=v["measured_panel"][q["query_parent"]]
        q[name+"_forecast"]=v["forecast_panel"][q["query_parent"]]
    np.testing.assert_array_equal(panels["original"]["donor_window"],panels["nonmt"]["donor_window"])
    q["donor_parent"]=panels["original"]["donor_window"][q["query_parent"]]
    args.out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(args.out/"queries.npz",**q)
    scores={}
    for name in PANELS:
        for mode in MODES:
            for half,label in enumerate(("A_to_B","B_to_A")):
                path=Path(name)/mode/label
                scores[str(path)]=train(q,d,w,panels[name],mode,half,args.out/path)
                print(str(path),flush=True)
    coverage={}
    for a,study in enumerate(q["studies"]):
        for role in ("train","val","test"):
            for h in (1,2):
                r=(q["study"]==a)&(q["split"]==role)&(q["horizon"]==h)
                coverage[f"{study}/{role}/h{h}"]=dict(rows=int(r.sum()),pools=np.unique(q["group_id"][r]).tolist(),
                                                    physical_hours=np.unique(q["hours_after_cut"][r]).tolist())
    summary=dict(edge_hash=check["edge_features_hash"],capacity_weights_sha=base.file_hash(args.capacity/"weights.npz"),
                 panels_summary_sha=base.file_hash(args.panel_control/"summary.json"),regularization_ratio=ALPHA,coverage=coverage,
                 evaluation="Opposite gene half only. Previously evaluated cultures. Fixed upstream representations, readers and stage references used all supported training genes and stages.",
                 scores=scores)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("edges","capacity","panel-control","out"):
        p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
