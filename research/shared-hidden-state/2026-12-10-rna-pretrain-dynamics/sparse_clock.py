"""Endpoint-only latent flow and identifiability of the clock inside an observed interval."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

import rna_flow as base


E = np.round(np.linspace(-.8,.8,17), 1)
PROTOCOLS = {"Cuomo":(24.,48.,72.), "Jerber":(264.,720.,1248.)}


def phi(u, e):
    if u == 0 or u == 1:
        return u
    return u + e*np.sin(np.pi*u)/np.pi


def matrix(model, study, levels):
    n = len(model["bias"])
    z = np.vstack((np.zeros(n),np.eye(n)))
    x = np.column_stack((z, *(np.full(len(z),study == s) for s in levels[1:])))
    delta = base.apply(model,x)
    g = np.zeros((n+1,n+1))
    g[:-1,:-1] = delta[1:] - delta[:1]
    g[-1,:-1] = delta[0]
    return g


def move(z, operator):
    return z @ operator[:-1,:-1] + operator[-1,:-1]


def windows(data):
    trajectory, t, h = data["trajectory_id"],data["source_time_hours"],data["elapsed_hours"]
    study = data["background_id"]
    first,last = [],[]
    for tr in np.unique(trajectory):
        rows = np.flatnonzero(trajectory == tr)
        s, = np.unique(study[rows])
        a,m,b = PROTOCOLS[str(s)]
        i = rows[(t[rows]==a) & (t[rows]+h[rows]==m)]
        j = rows[(t[rows]==m) & (t[rows]+h[rows]==b)]
        if len(i) == 0 or len(j) == 0:
            continue
        assert len(i) == len(j) == 1
        first.append(i[0]); last.append(j[0])
    i,j = np.array(first),np.array(last)
    for k in ("trajectory_id","background_id","group_id","split"):
        np.testing.assert_array_equal(data[k][i], data[k][j])
    np.testing.assert_array_equal(data["target_id"][i], data["source_id"][j])
    return i,j


def fit_endpoints(train):
    s, pool, traj = [train[k] for k in ("study","group","traj")]
    z0,z1 = train["z0"],train["z1"]
    origins = np.r_[train["id0"],train["id1"]]
    w_nodes = base.balance(np.tile(s,2),np.tile(pool,2),np.tile(traj,2),origins)
    z = np.concatenate((z0,z1))
    mu = w_nodes @ z
    sd = np.sqrt(w_nodes @ ((z-mu)**2)); sd[sd < 1e-8] = 1
    a,b = (z0-mu)/sd,(z1-mu)/sd
    delta = b-a
    studies = np.unique(s)
    w = base.balance(s,pool,traj)
    labels = np.column_stack([s==study for study in studies[1:]]) if len(studies)>1 else np.empty((len(s),0))
    design = np.vstack([np.column_stack((a+u*delta,labels)) for u in base.U])
    field = base.ridge(design,np.tile(delta,(len(base.U),1)),np.concatenate([q*w for q in base.QUAD]),base.PENALTY)
    saved = dict(latent_mean=mu,latent_scale=sd,train_population_ids=origins,train_trajectory=traj,
                 train_source_edge=train["first"],train_terminal_edge=train["last"],studies=studies,e_grid=E)
    base.store(saved,"phase_field",field)
    fits = {}
    for n, study in enumerate(studies):
        ii = np.flatnonzero(s == study)
        ww = base.balance(pool[ii],traj[ii])
        axes = np.flatnonzero((train["mask0"][ii] & train["mask1"][ii]).all(axis=0))
        if not len(axes):
            raise ValueError(f"No common measured training endpoint coordinates for {study}")
        x0,x1 = train["rna0"][ii][:,axes],train["rna1"][ii][:,axes]
        gn = matrix(field,study,studies)
        reader = base.ridge(np.vstack((a[ii],b[ii])),np.vstack((x0,x1)),np.tile(ww/2,2),base.PENALTY)
        direct_rna = base.ridge(x0, x1, ww, base.PENALTY)
        direct_z = base.ridge(a[ii], b[ii], ww, base.PENALTY)
        fits[study] = (axes,gn,reader,direct_rna,direct_z)
        prefix = f"s{n}"
        for tag, model in (("reader",reader),("direct_rna",direct_rna),("direct_z",direct_z)):
            base.store(saved,prefix+"_"+tag,model)
        saved[prefix+"_axes"],saved[prefix+"_generator"] = axes,gn
        for key, v in (("source_rna",x0),("end_rna",x1),("source_z",a[ii]),("end_z",b[ii])):
            saved[prefix+"_common_"+key] = ww @ v
    return saved, fits


def pool_scores(p,y,group):
    finite = np.isfinite(p-y).all(axis=1)
    values = np.sqrt(np.mean((p[finite]-y[finite])**2,axis=1))
    score = {str(g): float(values[group[finite]==g].mean()) for g in np.unique(group[finite])}
    return {"mean":float(np.mean(list(score.values()))) if score else None,"by_pool":score,"n":int(finite.sum())}


def evaluate_study(study,n,ix,meta,data,fits,saved,outdir):
    i,j = meta["first"][ix],meta["last"][ix]
    group,split = meta["group"][ix],meta["split"][ix]
    axes,g,reader,direct_rna,direct_z = fits[study]
    mean,sd = saved["latent_mean"],saved["latent_scale"]
    z0,zm,z1 = [(v-mean)/sd for v in (data["source_z"][i],data["source_z"][j],data["target_z"][j])]
    x0,xm,x1 = (data["source_rna"][i][:,axes],data["source_rna"][j][:,axes],data["target_rna"][j][:,axes])
    if not all(np.isfinite(v).all() for v in (x0,xm,x1)):
        raise ValueError(f"Evaluation missing an endpoint-trained RNA coordinate for {study}")
    t0,tm,t1 = PROTOCOLS[str(study)]
    u = (tm-t0)/(t1-t0)
    total = expm(g)
    end = move(z0,total)
    local = np.arange(len(i))
    # Rotations are confined to the same study, physical schedule and split.
    donor = base.donor_map(local,local,group,np.full(len(i),study),np.full(len(i),t0),
                          np.ones(len(i)),split)
    times = np.unique([0.,.25,.5,.75,1.,u])
    mids,read_mid,restarts,restart_rna,swaps,swap_rna,curves=[],[],[],[],[],[],[]
    composition_error, endpoint_error = 0.,0.
    for e in E:
        phase = phi(u,e)
        first,second = expm(phase*g),expm((1-phase)*g)
        mid = move(z0,first)
        composition_error = max(composition_error,float(np.max(abs(first @ second-total))))
        endpoint_error = max(endpoint_error,float(np.max(abs(move(mid,second)-end))))
        np.testing.assert_allclose(move(mid,second),end,rtol=1e-9,atol=1e-9)
        restart = move(zm,second)
        wrong = z0 + (mid[donor]-z0[donor])
        wrong[donor < 0] = np.nan
        swap = move(wrong,second)
        curves.append(np.stack([move(z0,expm(phi(p,e)*g)) for p in times]))
        mids.append(mid); read_mid.append(base.apply(reader,mid))
        restarts.append(restart); restart_rna.append(base.apply(reader,restart))
        swaps.append(swap); swap_rna.append(base.apply(reader,swap))
    pred = dict(first=i,last=j,study=np.full(len(i),study),group=group,split=split,
                trajectory=meta["traj"][ix],source_id=meta["id0"][ix],mid_id=meta["idm"][ix],end_id=meta["id1"][ix],
                source_z=z0,true_mid_z=zm,true_end_z=z1,source_rna=x0,true_mid_rna=xm,true_end_rna=x1,
                e_grid=E,genes=axes,feature_names=data["feature_names"][axes],
                physical_hours=np.array([t0,tm,t1]),curve_hours=t0+times*(t1-t0),
                curve_z=np.stack(curves),pred_mid_z=np.stack(mids),pred_mid_rna=np.stack(read_mid),
                pred_end_z=end,pred_end_rna=base.apply(reader,end),
                restart_end_z=np.stack(restarts),restart_end_rna=np.stack(restart_rna),
                swap_end_z=np.stack(swaps),swap_end_rna=np.stack(swap_rna),donor_window=donor)
    for key in ("source_canonical_donor_id","source_donor_id","source_sample_id","target_sample_id"):
        if key in data:
            pred[key] = data[key][j if key.startswith("target_") else i]
    for space, x, direct in (("rna",x0,direct_rna),("z",z0,direct_z)):
        d = base.apply(direct,x)
        prefix = f"s{n}_common_"
        a=saved[prefix+"source_"+space]; b=saved[prefix+"end_"+space]
        pred["direct_end_"+space] = d
        pred["direct_mid_"+space] = x + u*(d-x)
        pred["common_end_"+space] = np.broadcast_to(b,x.shape)
        pred["common_mid_"+space] = np.broadcast_to(a+u*(b-a),x.shape)
    score, anchors, ranges = {}, {}, {}
    # The learned field, coordinate scaling, readout and all baselines are now
    # frozen. Each alternative selector sees a single training pool's midpoints.
    for anchor in np.unique(group[split=="train"]):
        k = (split=="train") & (group==anchor)
        loss = np.mean((pred["pred_mid_z"][:,k]-zm[k])**2,axis=(1,2))
        best = min(range(len(E)),key=lambda a:(float(loss[a]),abs(float(E[a])),float(E[a])))
        donors = pred.get("source_canonical_donor_id",pred["trajectory"])
        anchors[str(anchor)] = dict(n=int(k.sum()), donors=int(len(np.unique(donors[k]))),
                                    selected_index=best,e=float(E[best]),anchor_loss=loss.tolist())
    for role in ("val","test"):
        sel = split==role
        if not sel.any():
            continue
        by_e = {}
        for b,e in enumerate(E):
            by_e[str(float(e))] = {
                key:pool_scores(pred[key][:,sel][b],target[sel],group[sel])
                for key,target in (("pred_mid_z",zm),("pred_mid_rna",xm),("restart_end_z",z1),
                                   ("restart_end_rna",x1),("swap_end_z",z1),("swap_end_rna",x1))}
        common_scores = {}
        for target,obs_z,obs_r in (("mid",zm,xm),("end",z1,x1)):
            for space, truth in (("z",obs_z),("rna",obs_r)):
                for head in ("direct","common","source"):
                    key = head+"_"+space if head=="source" else head+"_"+target+"_"+space
                    common_scores[head+"_"+target+"_"+space] = pool_scores(pred[key][sel],truth[sel],group[sel])
                if target == "end":
                    common_scores["flow_end_"+space] = pool_scores(pred["pred_end_"+space][sel],truth[sel],group[sel])
        score[role] = dict(clocks=by_e,endpoint_and_baselines=common_scores)
        for a in anchors.values():
            a[role] = by_e[str(a["e"])]
        ranges[role] = {}
        for key in ("pred_mid_z","pred_mid_rna","restart_end_z","restart_end_rna"):
            v = [a[role][key]["mean"] for a in anchors.values()]
            ranges[role][key] = dict(mean=float(np.mean(v)),min=float(np.min(v)),max=float(np.max(v)),
                                     sd=float(np.std(v)))
    dest = outdir/str(study)
    dest.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(dest/"predictions.npz",**pred)
    return dict(phase=u,genes=len(axes),paths=len(i),composition_max_abs=composition_error,
                endpoint_clock_max_abs=endpoint_error,by_role=score,anchors=anchors,across_anchor=ranges)


def main(args):
    with np.load(args.edges,allow_pickle=False) as data:
        i,j = windows(data)
        meta = dict(first=i,last=j,study=data["background_id"][i],group=data["group_id"][i],
                    traj=data["trajectory_id"][i],split=data["split"][i],
                    id0=data["source_id"][i],idm=data["source_id"][j],id1=data["target_id"][j])
        train = meta["split"]=="train"
        t = {k:v[train] for k,v in meta.items()}
        t.update(z0=data["source_z"][i[train]],z1=data["target_z"][j[train]],
                 rna0=data["source_rna"][i[train]],rna1=data["target_rna"][j[train]],
                 mask0=data["source_mask"][i[train]],mask1=data["target_mask"][j[train]])
        end_ids = set(t["id0"])|set(t["id1"])
        if end_ids & set(meta["idm"]):
            raise ValueError("A hidden midpoint also occurs in the endpoint training set")
        args.out.mkdir(parents=True,exist_ok=True)
        saved,fits = fit_endpoints(t)
        np.savez_compressed(args.out/"weights.npz",**saved)
        # Post-fit scoring and one-pool calibration are the only consumers of the
        # midpoint observations. Neither changes the field or the RNA readout.
        report = {str(s):evaluate_study(s,n,np.flatnonzero(meta["study"]==s),meta,data,fits,saved,args.out)
                  for n,s in enumerate(saved["studies"])}
    digest = hashlib.sha256()
    with args.edges.open("rb") as stream:
        for block in iter(lambda:stream.read(2**20),b""):
            digest.update(block)
    parent_summary = args.edges.parent/"summary.json"
    parent = json.loads(parent_summary.read_text(encoding="utf-8")) if parent_summary.is_file() else {}
    summary = dict(studies=report,edge_file_sha256=digest.hexdigest(),native_parent_hash=parent.get("parent_hash"),
                   training_trajectories=int(train.sum()),training_unique_endpoint_ids=len(end_ids),
                   midpoint_ids_used_to_fit_field=0,penalty=base.PENALTY,e_grid=E.tolist(),
                   fixed_clocks=[-.8,0.,.8],anchor_range="descriptive spread across single training pools")
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--edges",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    main(p.parse_args())
