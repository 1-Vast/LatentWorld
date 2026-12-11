"""Diagnose absolute-readout offset and transport of measured RNA changes."""
import argparse
import json
from pathlib import Path

import numpy as np

import rna_flow as base
from external import load, stages


DIRECTIONS = ("A_to_B","B_to_A")
FIELDS = ("blind","original","paired")
EXTERNAL = ("HUES8","Blake_GSE98411")


def candidates(centers, start, end, z0, reader, bias, forecasts):
    """D(z1,t1)-D(z0,t0) = (mu1-mu0) + (z1-z0) D; bias cancels."""
    y0 = centers[start]+z0@reader+bias
    shift = centers[end]-centers[start]
    preds = {"zero":np.zeros_like(y0),"stage":shift}
    for name,endpoint in forecasts.items():
        preds[name] = endpoint-y0
        preds[name+"_latent"] = endpoint-(centers[end]+z0@reader+bias)
        np.testing.assert_allclose(preds[name],shift+preds[name+"_latent"],atol=2e-12,equal_nan=True)
    return y0,preds


def moments(pred,truth,axes,weights):
    x,y = pred[:,axes],truth[:,axes]
    if x.shape[1] == 0 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Changes must be finite on the registered measured coordinates")
    return [float(weights@v.mean(axis=1)) for v in (x*x,y*y,x*y)]


def source_fit(q,c,raw,offset,source):
    fit = np.flatnonzero((q["split"]=="train") & (q["study"]==source))
    source_hours,cut_hours,target_hours = (q[k][fit] for k in ("source_hours","cut_hours","target_hours"))
    tags = np.column_stack((source_hours,cut_hours,target_hours))
    schedules,tag = np.unique(tags,axis=0,return_inverse=True)
    np.testing.assert_array_equal(schedules,np.array([[0,24,48],[0,24,72],[24,48,72]]))
    w = base.balance(tag,q["group_id"][fit],q["trajectory_id"][fit])
    np.testing.assert_allclose(np.bincount(tag,weights=w),np.full(len(schedules),1/len(schedules)))
    measured = raw[q["source_edge"][fit]]
    change = q["truth"][fit]-measured
    s,e = stages(c,source,source_hours), stages(c,source,target_hours)
    alphas,records = {},{}
    saved = dict(train_rows=fit,train_weights=w,training_schedules=schedules)
    for half,direction in enumerate(DIRECTIONS):
        ys = load(offset/"source"/direction/"predictions.npz",[k+"_rna" for k in FIELDS])
        y0,pred = candidates(c["rna_reference"],s,e,q["source_z"][fit],q["reader_slope"],
                             c["predict4_reader_bias"],{k:ys[k+"_rna"][fit] for k in FIELDS})
        axes = np.flatnonzero(c["support"][source] & (q["gene_half"]==half))
        saved[direction+"_train_genes"] = axes
        alphas[direction],records[direction] = {},{}
        for name,x in pred.items():
            p2,y2,xy = moments(x,change,axes,w)
            signed = xy/p2 if p2>0 else 0.
            alpha = float(np.clip(signed,0.,1.))
            alphas[direction][name] = alpha
            saved[direction+"_"+name] = np.array(alpha)
            records[direction][name] = dict(alpha=alpha,signed_ols=signed,train_predict_energy=p2,
                                            train_true_energy=y2,train_cross=xy)
    return alphas,records,saved


def diagnostics(x,y,axes,w,alpha):
    p2,y2,xy = moments(x,y,axes,w)
    oracle = xy/p2 if p2 else 0.
    def score(a):
        mse = max(0.,y2+a*a*p2-2*a*xy)
        return dict(rmse=float(np.sqrt(mse)),mse=mse,gain_vs_zero=y2-mse,
                    r2_vs_zero=(1-mse/y2 if y2 else None))
    return dict(fixed=score(1.),source_shrunk=score(alpha),source_alpha=alpha,
                signed_cosine=(xy/np.sqrt(p2*y2) if p2>0 and y2>0 else None),
                predicted_rms=float(np.sqrt(p2)),observed_rms=float(np.sqrt(y2)),
                amplitude_ratio=(float(np.sqrt(p2/y2)) if y2 else None),
                oracle_signed_ols=float(oracle),oracle_bounded_alpha=float(np.clip(oracle,0,1)),
                oracle_bounded_diagnostic=score(np.clip(oracle,0,1)))


def run_external(label,direction,half,q,c,source,axes,means,root,offset,out):
    folder = root/label
    query = load(folder/"queries.npz",("source_id","cut_id","end_id","group","donor","start","horizon",
                                      "source_mask","endpoint_mask","truth"))
    data = load(folder/"nonmt"/"joint"/direction/"predictions.npz",
                ("source_z","persist_rna","scored","blind_rna","future_rna","future_end_z","panel_mask"))
    obs_path = offset/label/direction
    matching = load(obs_path/"rows.npz",("source_id","cut_id","end_id","truth","scored","transition"))
    for key in ("source_id","cut_id","end_id","truth"):
        np.testing.assert_array_equal(query[key],matching[key])
    np.testing.assert_array_equal(data["scored"],matching["scored"])
    assert data["scored"][:,axes].all() and np.all(q["gene_half"][axes]==1-half)
    h = query["horizon"]
    starts = query["start"]
    times = starts+24*(1+h)
    s,e = stages(c,source,starts),stages(c,source,times)
    observed = data["persist_rna"]
    true_change = query["truth"]-observed
    opts = load(obs_path/"predictions.npz",[*[k+"_rna" for k in FIELDS],"paired_delta_mid","original_delta_mid"])
    endpoints = {k:opts[k+"_rna"] for k in FIELDS}
    np.testing.assert_allclose(endpoints["blind"],data["blind_rna"],atol=1e-9,equal_nan=True)
    np.testing.assert_allclose(endpoints["original"],data["future_rna"],atol=1e-8,equal_nan=True)
    y0,pred = candidates(c["rna_reference"],s,e,data["source_z"],q["reader_slope"],c["predict4_reader_bias"],endpoints)
    # Replay the latent difference directly from the saved eight-dimensional end state and transport.
    z1 = data["future_end_z"]
    zblind = z1-np.einsum("ni,nij->nj",opts["original_delta_mid"],matching["transition"])
    zpair = zblind+np.einsum("ni,nij->nj",opts["paired_delta_mid"],matching["transition"])
    for name,z in (("original",z1),("blind",zblind),("paired",zpair)):
        derived = (z-data["source_z"])@q["reader_slope"][:,axes]
        np.testing.assert_allclose(derived,pred[name+"_latent"][:,axes],atol=2e-8,rtol=2e-7)
    p = out/label/direction
    p.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(p/"changes.npz",axes=axes,source_id=query["source_id"],end_id=query["end_id"],
        horizon=h,start_hours=starts,donor=query["donor"],group=query["group"],source=observed[:,axes],
        truth=true_change[:,axes],read_origin=y0[:,axes],
        **{k+"_delta":x[:,axes] for k,x in pred.items()})
    summary = {}
    for horizon in np.unique(h):
        sub = h==horizon
        group,donor = query["group"][sub],query["donor"][sub]
        wm = base.balance(donor,group)
        units = {"all":np.ones(len(wm),bool),**{str(g):donor==g for g in np.unique(donor)}}
        metrics = {}
        for unit,sel in units.items():
            rows = np.flatnonzero(sub)[sel]
            w = wm[sel]/wm[sel].sum()
            true = true_change[rows]
            methods = {}
            for name,x in pred.items():
                v = diagnostics(x[rows],true,axes,w,means[name])
                if name in FIELDS:
                    # Absolute predictor errs by e0 + e_delta; anchored predictor errs by e_delta.
                    e0 = (y0-observed)[np.ix_(rows,axes)]
                    ed = (x-true_change)[np.ix_(rows,axes)]
                    offset_energy = float(w@(e0**2).mean(axis=1))
                    cross = float(2*w@(e0*ed).mean(axis=1))
                    absolute = endpoints[name][np.ix_(rows,axes)]-query["truth"][np.ix_(rows,axes)]
                    abs_mse = float(w@(absolute**2).mean(axis=1))
                    np.testing.assert_allclose(abs_mse,v["fixed"]["mse"]+offset_energy+cross,atol=2e-10)
                    v["absolute_decomposition"] = dict(uncorrected_mse=abs_mse,anchored_mse=v["fixed"]["mse"],
                                                       origin_readout_mse=offset_energy,cross_term=cross)
                methods[name] = v
            metrics[unit] = methods
        summary[str(horizon)] = dict(n_windows=int(sub.sum()),n_groups=len(np.unique(group)),
                                      n_donors=len(np.unique(donor)),genes=len(axes),
                                      observed_markers=sorted(np.unique(data["panel_mask"][sub].sum(1)).tolist()),
                                      all=metrics.pop("all"),per_donor=metrics)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("edges","capacity","future","external","offset","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    prior = json.loads((args.offset/"summary.json").read_text())
    assert prior["queries_sha"]==base.file_hash(args.future/"queries.npz")
    assert prior["capacity_sha"]==base.file_hash(args.capacity/"weights.npz")
    assert prior["training_edges_sha"]==base.file_hash(args.edges)
    q = load(args.future/"queries.npz",("source_edge","source_z","source_hours","cut_hours","target_hours",
        "reader_slope","truth","split","study","studies","group_id","trajectory_id","gene_half","feature_names"))
    c = load(args.capacity/"weights.npz",("rna_reference","stage_keys","support","predict4_reader_bias"))
    source = np.flatnonzero(q["studies"]=="Cuomo").item()
    raw = load(args.edges,("source_rna","feature_names"))
    np.testing.assert_array_equal(q["feature_names"],raw["feature_names"])
    alphas,source_scores,weights = source_fit(q,c,raw["source_rna"],args.offset,source)
    np.savez_compressed(args.out/"source_scales.npz",**weights)
    # Freeze source coefficients before reading either external study. Only platform coverage
    # determines the common scoring axes; neither external source filters the fitted scales.
    assert prior["external_manifest_sha"]==base.file_hash(args.external/"summary.json")
    shared = c["support"][source].copy()
    for label in EXTERNAL:
        masks = load(args.external/label/"queries.npz",("source_mask","endpoint_mask"))
        shared &= masks["source_mask"].all(axis=0)&masks["endpoint_mask"].all(axis=0)
    summary = dict(estimand="Measured endpoint RNA minus same-window measured origin RNA",
                   score_common_platform_genes=int(np.sum(shared & (q["gene_half"]>=0))),
                   source_scales=source_scores,training_schedule_hours=weights["training_schedules"].tolist(),
                   training_rows=len(weights["train_rows"]),external={})
    for label in EXTERNAL:
        summary["external"][label] = {}
        for half,direction in enumerate(DIRECTIONS):
            axes = np.flatnonzero(shared & (q["gene_half"]==1-half))
            summary["external"][label][direction] = run_external(label,direction,half,q,c,source,axes,
                alphas[direction],args.external,args.offset,args.out)
    (args.out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    (args.out/"verification.json").write_text(json.dumps(dict(verified=True,
        controls=["same biological source/endpoint identities and coverage",
                  "frozen prior matches both original endpoint archives",
                  "RNA change equals stage mean change plus real propagated eight-dimensional change",
                  "absolute endpoint MSE equals anchored change MSE plus origin decoder MSE and cross term",
                  "source scale fitted before external archive, opposite evaluation gene halves"]),indent=2)+"\n")


if __name__=="__main__":
    main()
