"""Deploy the frozen Cuomo-calibrated RNA update at real 24+24 h intervals."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import capacity as cap
import rna_flow as base
from src.world.data import GeneStats
from src.world.training import load_world, read


PARENT = "3eb4008e2ff2f897d67a4a51d506bcc4fd1208d7cc1c714d04f961537465db0e"
HUES8 = "69d5ea2c1fc312de7ab56a7717e67ce3c9ec5bb6cc2bd54a19300a5affd3f5e1"


def load(path, keys=None):
    with np.load(path, allow_pickle=False) as data:
        return {k:data[k] for k in (data.files if keys is None else keys)}


def model(weights, prefix):
    return {k:weights[prefix+"_"+k] for k in ("mean","scale","bias","coef")}


def checked_nodes(d, names):
    np.testing.assert_array_equal(d["feature_names"],names)
    n = len(d["node_id"])
    assert len(set(d["node_id"])) == n and d["native"].shape == (n,24) and d["rna"].shape == (n,len(names))
    assert d["observed"].dtype == bool and d["observed"].shape in ((len(names),),(n,len(names)))
    d["observed"] = np.broadcast_to(d["observed"],d["rna"].shape)
    assert np.isfinite(d["rna"][d["observed"]]).all() and np.isfinite(d["native"]).all()
    assert str(d["parent_sha256"].item()) == PARENT
    assert len({(str(g),float(t)) for g,t in zip(d["group_id"],d["hours"])}) == n
    for g in np.unique(d["group_id"]):
        assert len(set(d["donor_id"][d["group_id"] == g])) == 1
    return d


@torch.inference_mode()
def encode(source,valid,obs,model,stats,device):
    z = []
    for start in range(0,len(source),4):
        x = torch.as_tensor(source[start:start+4],device=device,dtype=torch.float32)
        v = torch.as_tensor(valid[start:start+4],device=device)
        o = torch.as_tensor(obs[start:start+4],device=device)
        x = stats.transform(x,o)
        state = model.initial_state(dict(x=x, valid=v, observed=o))
        z.append(model.state_mean(state).detach().cpu().numpy().astype(float))
    return np.concatenate(z)


def bag_nodes(path, names, world, stats, device, mask=None):
    hues = mask is None
    keys = ("source_id","target_id","group_id","trajectory_id","source_time_hours","elapsed_hours",
            "background_id","split","feature_names")
    with np.load(path,allow_pickle=False) as f:
        d = {k:f[k] for k in keys}
        np.testing.assert_array_equal(d["feature_names"],names)
        select = np.flatnonzero(np.ones(len(d["split"]),bool) if hues else
                                ((d["background_id"] == "Cuomo") & (d["split"] == "test")))
        entries = {}
        for side in ("source","target"):
            # The formal archive embeds all cultures, so slice each decompressed block once.
            source = f[side+"_x"][select]
            valid = f[side+"_valid"][select]
            o = f[side+"_observed"][select]
            observed = o[:,None,:] & valid[:,:,None] if o.ndim == 2 else o & valid[:,:,None]
            if mask is not None:
                observed = observed & mask
            native = encode(source,valid,observed,world,stats,device)
            count = observed.sum(axis=1)
            mean = np.where(observed,source,0.).sum(axis=1,dtype=float)/np.maximum(count,1)
            mean[count == 0] = np.nan
            for i,r in enumerate(select):
                node = str(d[side+"_id"][r])
                t = d["source_time_hours"][r]+(d["elapsed_hours"][r] if side=="target" else 0.)
                # HUES8 has one cell line in two physical culture batches. For Cuomo use
                # trajectories for chaining, but weight original independent pools equally.
                group = str(d["trajectory_id"][r])
                donor = "HUES8" if hues else str(d["group_id"][r])
                if node in entries:
                    old = entries[node]
                    assert old[:3] == (group,donor,t)
                    np.testing.assert_allclose(mean[i],old[3],equal_nan=True)
                    np.testing.assert_allclose(native[i],old[5],atol=1e-5,rtol=1e-5)
                else:
                    entries[node] = (group,donor,t,mean[i],count[i]>0,native[i])
    g,donor,hours,rna,observed,native = map(np.asarray,zip(*entries.values()))
    return checked_nodes(dict(feature_names=names,node_id=np.array(list(entries)),rna=rna,observed=observed,
                              native=native,group_id=g,donor_id=donor,hours=hours,parent_sha256=np.array(PARENT),
                              study=np.array("HUES8" if hues else "Cuomo_masked")),names)


def windows(nodes):
    by = {(str(g),float(t)):i for i,(g,t) in enumerate(zip(nodes["group_id"],nodes["hours"]))}
    rows = [(i,by[g,t+24],by[g,t+24*(1+h)],h) for (g,t),i in sorted(by.items())
            for h in (1,2) if t in (0.,24.) and t+24*(1+h)<=72. and (g,t+24) in by
            and (g,t+24*(1+h)) in by and (h==1 or (g,t+48) in by)]
    if not rows:
        raise ValueError("No complete, ordered 0/24 h starts with two 24 h steps")
    return np.asarray(rows).T


def stages(c, source, times):
    keys = {(int(k),float(t)):i for i,(k,t) in enumerate(c["stage_keys"])}
    return np.array([keys[source,float(t)] for t in times])


def origin_state(c, native, rna, mask, stage):
    s = ((native-c["static_mean"])/c["static_scale"]) @ c["static_pca"]/c["pc_sd"] - c["static_reference"][stage]
    axes = c["shared_axes"]
    residual = np.where(mask[:,axes],rna[:,axes]-c["rna_reference"][np.ix_(stage,axes)],0.)
    # Missing transcript levels use the corresponding frozen training-stage mean.
    predictive = ((residual-s[:,:4]@c["partial_static"])/np.sqrt(c["source_energy"]))@c["rrr_basis"]
    return np.column_stack((s[:,:4],predictive/c["predict4_rna_scale"]))


def direct(d, source, time, rna, observed, native, measured, panel_mask, key):
    p = f"direct_s{source}_"
    axes = d[p+"axes"]
    lookup = {tuple(v):k for k,v in enumerate(d[p+"schedule"])}
    sched = np.array([lookup[float(t),24.,24.] for t in time])
    values = d[p+"target_reference"][sched]+d[p+"target_mean"]
    for name,inp,mask in (("source",rna[:,axes],observed[:,axes]),
                          ("native",native,np.ones_like(native,dtype=bool)),
                          ("panel",measured,panel_mask)):
        baseline = d[p+name+"_reference"][sched]+d[p+name+"_mean"]
        standardized = np.where(mask,inp-baseline,0.)/d[p+name+"_scale"]
        values += standardized @ d[p+key+"_"+name+"_coef"]
    return axes, values


def compute(c, p, g, source, nodes, idx, panel, drop_marker=None):
    i,j,end,horizon = idx
    s = nodes["hours"][i]
    mid_hours = s+24.
    a,b,k = (stages(c,source,t) for t in (s,mid_hours,mid_hours+24*horizon))
    source_rna, native = nodes["rna"][i],nodes["native"][i]
    source_obs = nodes["observed"][i]
    panel_obs = nodes["observed"][np.ix_(j,panel)]
    if drop_marker is not None:
        panel_obs[:,panel==drop_marker] = False
    measured = nodes["rna"][np.ix_(j,panel)]
    start = origin_state(c,native,source_rna,source_obs,a)
    scale = c["time_unit"][source]
    u = np.full(len(i),source)
    h = np.full(len(i),24./scale)
    field = model(c,"predict4_field")
    def flow(z,t):
        return cap.advance(field,z,t/scale,h,u,len(c["studies"]),False)
    def roll(z):
        first = flow(z,mid_hours)
        longer = horizon == 2
        if longer.any():
            first[longer] = cap.advance(field,first[longer],(mid_hours[longer]+24)/scale,h[longer],
                                        u[longer],len(c["studies"]),False)
        return first
    def readout(z,stage):
        return c["rna_reference"][stage]+z@c["predict4_reader_slope"]+c["predict4_reader_bias"]
    mid = flow(start,s)
    forecast = readout(mid,b)[:,panel]
    innovation = np.where(panel_obs,measured-forecast,0.)/g["x_scale"]
    np.testing.assert_array_equal(g["panel_indices"],panel)
    result = {"source_z":start,"mid_z":mid,"observed_panel":np.where(panel_obs,measured,np.nan),
              "panel_mask":panel_obs,"forecast_panel":forecast,"innovation":innovation}
    open_z = roll(mid)
    methods = {"persist":np.where(source_obs,source_rna,np.nan),
               "common":c["rna_reference"][k],"blind":readout(open_z,k)}
    for name,weight in (("future","future_K"),("state","state_K")):
        s1 = mid+innovation@g[weight]
        z2 = roll(s1)
        result[name+"_mid_z"],result[name+"_end_z"] = s1,z2
        methods[name] = readout(z2,k)
    methods["end"] = readout(open_z+innovation@g["end_K"],k)
    axes = g["native_axes"]
    usable = source_obs[:,axes] & c["support"][source,axes]
    raw = np.where(usable,source_rna[:,axes]-c["rna_reference"][np.ix_(a,axes)],0.)
    clocks = np.column_stack((u,s/24,mid_hours/24,horizon,horizon))
    span = 24*horizon/scale-1.
    if "time_direct_K" in g:
        timed = np.column_stack((innovation,innovation*span[:,None]))
        methods["time_direct"] = readout(open_z+timed@g["time_direct_K"],k)
    blocks = [raw,native,innovation,clocks,innovation*span[:,None]]
    feature = np.column_stack([(x-g[f"native_mean{n}"])/g[f"native_scale{n}"] for n,x in enumerate(blocks)])
    native_delta = feature@g["native_feature_basis"]@g["native_K"]
    methods["native"] = readout(open_z+native_delta,k)
    for key in ("direct0","direct8"):
        short = horizon == 1
        axes,pred = direct(p,source,s[short],source_rna[short],source_obs[short],native[short],
                           measured[short],panel_obs[short],key)
        values = np.full_like(source_rna,np.nan,dtype=float)
        values[np.ix_(short,axes)] = pred
        methods[key] = values
    return methods, result


def metrics(pred,truth,mask,nodes,idx,eligible):
    i,_,_,h = idx
    out = {}
    for horizon in np.unique(h):
        result = {}
        for name,y in pred.items():
            ok = eligible & (h == horizon) & np.all(np.isfinite(y) | ~mask,axis=1) & mask.any(axis=1)
            if not ok.any():
                continue
            err = np.where(mask[ok],y[ok]-truth[ok],0.)
            mse = np.sum(err**2,axis=1)/mask[ok].sum(axis=1)
            units = nodes["donor_id"][i[ok]]
            batches = nodes["group_id"][i[ok]]
            w = base.balance(units,batches)
            result[name] = dict(rmse=float(w@np.sqrt(mse)),root_mean_mse=float(np.sqrt(w@mse)),
                windows=int(sum(ok)),donors_or_pools=len(set(units)),batches_or_trajectories=len(set(batches)),
                genes_min=int(mask[ok].sum(axis=1).min()),genes_max=int(mask[ok].sum(axis=1).max()),
                per_unit={str(g):float(np.average(np.sqrt(mse[units==g]),weights=w[units==g])) for g in np.unique(units)})
        out[str(horizon)] = result
    return out


def evaluate(label,nodes,c,q,reference,args,source,replay=False,drop_marker=None):
    folder = args.out/label
    folder.mkdir(parents=True,exist_ok=True)
    idx = windows(nodes)
    i,j,e,h = idx
    truth = nodes["rna"][e]
    nd = nodes["node_id"]
    study = str(nodes["study"].item())
    sub = dict(source_id=nd[i],cut_id=nd[j],end_id=nd[e],group=nodes["group_id"][i],
               donor=nodes["donor_id"][i],start=nodes["hours"][i],horizon=h,truth=truth,
               endpoint_mask=nodes["observed"][e],source_mask=nodes["observed"][i])
    np.savez_compressed(folder/"queries.npz",**sub)
    if replay:
        look = {(str(x),str(y),str(z)):n for n,(x,y,z) in enumerate(zip(q["source_id"],q["cut_id"],q["target_id"]))}
        qi = np.array([look[tuple(v)] for v in zip(nd[i],nd[j],nd[e])])
        assert np.all(q["split"][qi]=="test") and np.all(q["studies"][q["study"][qi]]=="Cuomo")
    report = dict(study=study,modeled_as=str(c["studies"][source]),windows=len(i),
                  donors_or_pools=np.unique(sub["donor"]).tolist(),groups=np.unique(sub["group"]).tolist(),
                  shared_axes=len(c["shared_axes"]),
                  missing_shared_origin_by_row=(~nodes["observed"][np.ix_(i,c["shared_axes"])]).sum(axis=1).tolist(),
                  arms={})
    for panel_name,panel_file in reference.items():
        panel = panel_file["panel_indices"]
        observed = nodes["observed"][np.ix_(j,panel)]
        if drop_marker is not None:
            observed[:,panel==drop_marker] = False
        seen = observed.sum(axis=1)
        for mode in ("joint","short_only"):
            for half,direction in enumerate(("A_to_B","B_to_A")):
                key = Path(panel_name)/mode/direction
                g = load(args.future/key/"weights.npz")
                pred,detail = compute(c,panel_file,g,source,nodes,idx,panel,drop_marker)
                # Endpoints may also be origins/cuts in different windows. Check each
                # query's predictions again with both its endpoint identifiers and values unused.
                dummy = np.full(len(i),-1,int)
                alt,_ = compute(c,panel_file,g,source,nodes,(i,j,dummy,h),panel,drop_marker)
                for name in pred:
                    np.testing.assert_array_equal(pred[name],alt[name])
                if replay:
                    old = load(args.future/key/"predictions.npz",["future_rna","state_rna","end_rna","native_rna","open_rna"])
                    ax = c["support"][source]
                    for name in ("future","state","end","native","blind"):
                        okey = "open_rna" if name=="blind" else name+"_rna"
                        np.testing.assert_allclose(pred[name][:,ax],old[okey][qi][:,ax],rtol=2e-4,atol=2e-4)
                mask = (nodes["observed"][e] & nodes["observed"][i] & c["support"][source] &
                        (q["gene_half"] == (1-half)))
                complete = seen == 8
                partial = (seen > 0) & ~complete
                report["arms"][key.as_posix()] = dict(panel_genes=panel.tolist(),measured_panel_by_row=seen.tolist(),
                    complete=metrics(pred,truth,mask,nodes,idx,complete),
                    partial=metrics(pred,truth,mask,nodes,idx,partial),
                    n_zero_marker_rows=int((seen==0).sum()),
                    missing_direct_origin_by_row=(~nodes["observed"][np.ix_(i,panel_file[f"direct_s{source}_axes"])]).sum(axis=1).tolist(),
                    mask_policy="Complete and partial panels scored separately. Missing innovations fixed at zero.")
                target = folder/key
                target.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(target/"predictions.npz",**detail,**{k+"_rna":v for k,v in pred.items()},
                                    scored=mask,complete=complete,source_indices=i,cut_indices=j,end_indices=e,horizon=h)
    (folder/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("hues8","formal","parent","capacity","panel-control","future","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    parser.add_argument("--nodes",type=Path,action="append",default=[])
    parser.add_argument("--device",default="cuda")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if base.file_hash(args.parent) != PARENT or base.file_hash(args.hues8) != HUES8:
        raise ValueError("Expected the audited HUES8 archive and frozen Tabula representation")
    parent = read(str(args.parent),"cpu")
    world = load_world(parent,args.device).eval().requires_grad_(False)
    stats = GeneStats(**parent["stats"])
    q = load(args.future/"queries.npz",("studies","support","gene_half","feature_names","source_id","cut_id",
                                        "target_id","study","split"))
    names = q["feature_names"]
    np.testing.assert_array_equal(names,parent["schema"]["feature_names"])
    needed = ("studies","support","stage_keys","static_mean","static_scale","static_pca","pc_sd",
              "static_reference","rna_reference","shared_axes","partial_static","source_energy","rrr_basis",
              "predict4_rna_scale","predict4_reader_slope","predict4_reader_bias","time_unit")
    c = load(args.capacity/"weights.npz",[*needed,*["predict4_field_"+k for k in ("mean","scale","bias","coef")]])
    source = np.flatnonzero(c["studies"]=="Cuomo").item()
    np.testing.assert_array_equal(c["studies"],q["studies"])
    np.testing.assert_array_equal(c["support"],q["support"])
    manifest = json.loads((args.future/"summary.json").read_text())
    assert manifest["capacity_weights_sha"] == base.file_hash(args.capacity/"weights.npz")
    assert manifest["panels_summary_sha"] == base.file_hash(args.panel_control/"summary.json")
    refs = {}
    for kind in ("original","nonmt"):
        path = args.panel_control/kind/"weights.npz"
        with np.load(path,allow_pickle=False) as f:
            refs[kind] = {k:f[k] for k in f.files if k.startswith(f"direct_s{source}_") or k=="panel_indices"}
    external = [("HUES8",bag_nodes(args.hues8,names,world,stats,args.device))]
    for path in args.nodes:
        data = checked_nodes(load(path,("feature_names","rna","observed","native","node_id","group_id",
                                         "donor_id","hours","study","parent_sha256")),names)
        external.append((str(data["study"].item()),data))
    assert len({s for s,_ in external}) == len(external)
    full = bag_nodes(args.formal,names,world,stats,args.device,np.ones(len(names),bool))
    full["study"] = np.array("Cuomo_unmasked")
    reports = {"Cuomo_unmasked":evaluate("Cuomo_unmasked",full,c,q,refs,args,source,True)}
    for study,data in external:
        if Path(study).name != study or study in (".","..") or study.startswith("Cuomo"):
            raise ValueError("Expected a distinct single-component external study identifier")
        reports[study] = evaluate(study,data,c,q,refs,args,source)
        mask = data["observed"].all(axis=0)
        cropped = bag_nodes(args.formal,names,world,stats,args.device,mask)
        key = "Cuomo_masked_"+study
        cropped["study"] = np.array(key)
        reports[key] = evaluate(key,cropped,c,q,refs,args,source)
        print(study,"complete",flush=True)
    logs = {"parent_sha":PARENT,"hues8_sha":HUES8,"formal_sha":base.file_hash(args.formal),
            "capacity_sha":manifest["capacity_weights_sha"],"source_reference":"Cuomo",
            "optional_archives":[{"filename":p.name,"sha256":base.file_hash(p)} for p in args.nodes],
            "exposure":"HUES8 and Cuomo outcomes previously inspected in the project",
            "sensitivity":"Mask intersection of every archived external node applied to all formal held-out cell bags.",
            "sources":reports}
    (args.out/"summary.json").write_text(json.dumps(logs,indent=2,allow_nan=False)+"\n")
    (args.out/"verification.json").write_text(json.dumps(dict(verified=True,unmasked_Cuomo_original_replay=True,
        original_tolerance=2e-4, frozen_hashes=True,endpoint_index_unused_in_forecast=True,
        horizons_after_cut=[24,48],external_studies=[s for s,_ in external]),indent=2)+"\n")


if __name__=="__main__":
    main()
