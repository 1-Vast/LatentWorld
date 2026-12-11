"""Cancel a marker-specific constant measurement offset in the frozen midpoint update."""
import argparse
import json
from pathlib import Path

import numpy as np

import external
import future_update as f


DIRECTIONS = ("A_to_B", "B_to_A")


def residuals(start, cut, pred_start, pred_cut, observed):
    # All methods get the same markers observed at BOTH visits, even for partial panels.
    r0 = np.where(observed, start - pred_start, 0.)
    r1 = np.where(observed, cut - pred_cut, 0.)
    change = r1 - r0
    shift = np.arange(1, 9, dtype=float) / 8
    invariant = np.where(observed, (cut + shift - pred_cut) - (start + shift - pred_start), 0.)
    np.testing.assert_allclose(change, invariant, atol=1e-12, rtol=1e-12)
    return dict(r0=r0, r1=r1, change=change, available=observed)


def features(r, scales, span):
    delta = r["change"] / scales["change_scale"]
    cut = r["r1"] / scales["old_scale"]
    origin = r["r0"] / scales["start_scale"]
    both = np.column_stack((origin, cut))
    return dict(paired=delta, paired_end=delta,
                paired_time_direct=np.column_stack((delta, delta*span[:,None])),
                separate_time_direct=np.column_stack((both, both*span[:,None])))


def fit(q, inputs, span, old, half):
    rows = f.eligible(q, "joint")
    wt = f.weights(q, rows)
    np.testing.assert_array_equal(rows, old["train_rows"])
    np.testing.assert_allclose(wt, old["train_weight"])
    def rms(a):
        s = np.sqrt(wt @ (a[rows]**2))
        return np.where(s < 1e-8, 1., s)
    np.testing.assert_allclose(rms(inputs["r1"]), old["x_scale"])
    model = dict(old_scale=old["x_scale"], old_K=old["future_K"], start_scale=rms(inputs["r0"]),
                 change_scale=rms(inputs["change"]), panel_indices=q["nonmt_panel_indices"],
                 train_rows=rows, train_weight=wt)
    groups, axes, flow, end = f.groups_for(q, half)
    errors = q["truth"] - q["open_rna"]
    for name, x in features(inputs, model, span).items():
        op = flow if name=="paired" else end
        model[name+"_K"], model[name+"_penalty"] = f.fit_operator(x,errors,groups,op,axes,rows,wt)
    return model


def forecast(r, model, J, D, blind, span):
    x = features(r, model, span)
    deltas = {k:v@model[k+"_K"] for k,v in x.items()}
    deltas["original"] = (r["r1"]/model["old_scale"])@model["old_K"]
    deltas["original_K_change"] = (r["change"]/model["old_scale"])@model["old_K"]
    pred = {"blind":blind}
    for name,d in deltas.items():
        end = f.map_rows(d,J) if name in ("original","original_K_change","paired") else d
        pred[name] = blind+end@D
    return pred,deltas


def save_predictions(directory,pred,deltas,r,mid,parent):
    updated_mid = mid+deltas["paired"]
    _,first,inverse = np.unique(parent,return_index=True,return_inverse=True)
    np.testing.assert_array_equal(updated_mid,updated_mid[first][inverse])
    directory.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(directory/"predictions.npz",**r,paired_updated_mid_z=updated_mid,
                        **{k+"_rna":v for k,v in pred.items()},
                        **{k+("_delta_mid" if k in ("paired","original","original_K_change") else "_delta_end"):v
                           for k,v in deltas.items()})


def external_score(label, root, dest, q, c, model, half):
    direction = DIRECTIONS[half]
    query = external.load(root/label/"queries.npz")
    data = f.subset(root/label/"nonmt"/"joint"/direction/"predictions.npz",
                    ("persist_rna","source_z","mid_z","observed_panel","forecast_panel","panel_mask","blind_rna","native_rna",
                     "future_rna","scored","horizon"))
    panel = model["panel_indices"]
    cu = np.flatnonzero(q["studies"]=="Cuomo").item()
    start = query["start"]
    h = query["horizon"]
    np.testing.assert_array_equal(h,data["horizon"])
    stage = external.stages(c,cu,start)
    D = q["reader_slope"]
    measured = data["persist_rna"][:,panel].astype(float)
    read = c["rna_reference"][np.ix_(stage,panel)]+data["source_z"]@D[:,panel]+c["predict4_reader_bias"][panel]
    available = query["source_mask"][:,panel]&data["panel_mask"]
    r = residuals(measured,data["observed_panel"],read,data["forecast_panel"],available)
    # Reuse the frozen Cuomo transport for exactly the same start, cut and end times.
    J = []
    for t,horizon in zip(start,h):
        rows = np.flatnonzero((q["study"]==cu)&(q["source_hours"]==t)&(q["horizon"]==horizon))
        if not len(rows):
            raise ValueError("External window lacks a matching physical-time source transport")
        cut, end = t+24, t+24*(1+horizon)
        assert np.all(q["cut_hours"][rows]==cut) and np.all(q["target_hours"][rows]==end)
        value = q["transition"][rows[0]]
        np.testing.assert_allclose(q["transition"][rows],np.broadcast_to(value,(len(rows),8,8)))
        J.append(value)
    span = 24*h/c["time_unit"][cu]-1.
    pred,delta = forecast(r,model,np.asarray(J),D,data["blind_rna"],span)
    equal_budget = (available==data["panel_mask"]).all(axis=1)
    np.testing.assert_allclose(pred["original"][equal_budget],data["future_rna"][equal_budget],rtol=2e-8,atol=2e-8)
    # This archived head used all cut-available markers; only compare on matched-budget rows.
    pred["archived_native"] = np.where(equal_budget[:,None],data["native_rna"],np.nan)
    mask = query["source_mask"] & query["endpoint_mask"] & q["support"][cu] & (q["gene_half"]==1-half)
    np.testing.assert_array_equal(mask,data["scored"])
    meta = dict(group_id=query["group"],donor_id=query["donor"])
    ix = np.arange(len(h))
    idx = (ix,ix,ix,h)
    both = available.sum(axis=1)
    paired = np.isin(query["source_id"],query["source_id"][h==2])
    metrics = {name:external.metrics(pred,query["truth"],mask,meta,idx,use) for name,use in
               (("complete",both==8),("partial",(both>0)&(both<8)),
                ("complete_matched_H1_H2",(both==8)&paired),("partial_matched_H1_H2",(both>0)&(both<8)&paired))}
    folder = dest/label/direction
    save_predictions(folder,pred,delta,r,data["mid_z"],query["source_id"])
    np.savez_compressed(folder/"rows.npz",**{k:query[k] for k in ("source_id","cut_id","end_id","group","donor","start","horizon")},
                        truth=query["truth"],scored=mask,start_panel=measured,start_read=read,
                        cut_panel=data["observed_panel"],cut_read=data["forecast_panel"],transition=np.asarray(J))
    return dict(markers_available_by_window=both.tolist(),n_zero=int(np.sum(both==0)),
                available_gene_ids=[q["feature_names"][panel][row].tolist() for row in available],scores=metrics)


def main(args):
    q = external.load(args.future/"queries.npz")
    manifest = json.loads((args.future/"summary.json").read_text())
    assert f.base.file_hash(args.edges)==manifest["edge_hash"]
    assert f.base.file_hash(args.capacity/"weights.npz")==manifest["capacity_weights_sha"]
    c = f.subset(args.capacity/"weights.npz",("rna_reference","stage_index","stage_keys","time_unit","predict4_reader_bias"))
    panel = q["nonmt_panel_indices"]
    raw = f.subset(args.edges,("source_rna","feature_names"))
    np.testing.assert_array_equal(q["feature_names"],raw["feature_names"])
    edge = q["source_edge"]
    stage = c["stage_index"][edge]
    measured = raw["source_rna"][np.ix_(edge,panel)].astype(float)
    D = q["reader_slope"]
    read = c["rna_reference"][np.ix_(stage,panel)]+q["source_z"]@D[:,panel]+c["predict4_reader_bias"][panel]
    ok = np.isfinite(measured)&np.isfinite(q["nonmt_measured"])
    if not ok.all():
        raise ValueError("The registered source experiment requires all eight markers at both visits")
    r = residuals(measured,q["nonmt_measured"],read,q["nonmt_forecast"],ok)
    span = q["hours_after_cut"]/c["time_unit"][q["study"]]-1.
    args.out.mkdir(parents=True,exist_ok=True)
    report = dict(marker_ids=q["feature_names"][panel].tolist(),source={},external={},external_manifest_sha=None,
                  queries_sha=f.base.file_hash(args.future/"queries.npz"),capacity_sha=manifest["capacity_weights_sha"],
                  training_edges_sha=manifest["edge_hash"])
    models = []
    # Finish every source fit before opening external archives.
    for half,direction in enumerate(DIRECTIONS):
        folder = args.future/"nonmt"/"joint"/direction
        old = f.subset(folder/"weights.npz",("x_scale","future_K","train_rows","train_weight","panel_indices"))
        np.testing.assert_array_equal(panel,old["panel_indices"])
        model = fit(q,r,span,old,half)
        models.append(model)
        pred,deltas = forecast(r,model,q["transition"],D,q["open_rna"],span)
        archive = f.subset(folder/"predictions.npz",("future_rna","native_rna"))
        np.testing.assert_allclose(pred["original"],archive["future_rna"],equal_nan=True,rtol=1e-9,atol=1e-10)
        pred["archived_native"]=archive["native_rna"]
        directory=args.out/"source"/direction
        save_predictions(directory,pred,deltas,r,q["mid_z"],q["query_parent"])
        np.savez_compressed(directory/"weights.npz",**model)
        report["source"][direction]=f.score(q,pred,1-half)
    np.savez_compressed(args.out/"source"/"rows.npz",start_panel=measured,start_read=read,cut_panel=q["nonmt_measured"],
                        cut_read=q["nonmt_forecast"],**{k:q[k] for k in ("source_id","cut_id","target_id","split","study",
                        "group_id","donor_id","query_parent","horizon","gene_half","support","truth")})
    ext = json.loads((args.external/"summary.json").read_text())
    assert ext["capacity_sha"]==manifest["capacity_weights_sha"]
    report["external_manifest_sha"]=f.base.file_hash(args.external/"summary.json")
    for label in ext["sources"]:
        report["external"][label]={direction:external_score(label,args.external,args.out,q,c,models[half],half)
                                   for half,direction in enumerate(DIRECTIONS)}
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("edges","capacity","future","external","out"):
        p.add_argument("--"+k,type=Path,required=True)
    main(p.parse_args())
