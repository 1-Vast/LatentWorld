"""Transport a frozen A549 prior-exposure response to the observed three-arm HPC experiment."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_model(path, target_genes):
    with np.load(path, allow_pickle=False) as f:
        src = f["gene"].astype(str)
        arm = 2 * f["history"].astype(int) + f["suffix"].astype(int)
        # Source working units are log2(1+CPM). The target's VSN array units have their own scale.
        y = f["expression"].astype(float) / np.log(2)
    genes, ii, jj = np.intersect1d(src, target_genes, return_indices=True)
    groups = np.stack([y[arm == a][:, ii] for a in range(4)])
    if groups.shape[:2] != (4, 3):
        raise ValueError("Expected three independent source libraries per arm")
    use = np.isfinite(groups).all((0, 1)) & (groups.mean(1).max(0) > 1)
    genes, jj, groups = genes[use], jj[use], groups[..., use]
    mu, var = groups.mean(1), groups.var(1, ddof=1) / groups.shape[1]
    # B0, B1: differences between the two histories under respectively vehicle or Dex.
    b0, b1, acute = mu[2] - mu[0], mu[3] - mu[1], mu[1] - mu[0]
    j = b1 - b0
    lo, hi = groups.min(1), groups.max(1)
    min_j = lo[3] + lo[0] - hi[2] - hi[1]
    max_j = hi[3] + hi[0] - lo[2] - lo[1]
    stable = (min_j > 0) | (max_j < 0)
    def reliability(signal, noise):
        w = np.zeros_like(signal)
        np.divide(noise, signal**2, out=w, where=signal!=0)
        return np.where(signal!=0, np.maximum(0, 1-w), 0)
    wj = reliability(j, var.sum(0))
    w0 = reliability(b0, var[2]+var[0])
    w1 = reliability(b1, var[3]+var[1])
    preds = dict(zero=np.zeros_like(b0), carry=b0, full=b1,
                 soft_interaction=b0+wj*j, supported_interaction=b0+stable*j,
                 both_soft=w0*b0+wj*j, direct_soft=w1*b1)
    panels = {"all": np.arange(len(genes)), "same_sign_J": np.flatnonzero(stable)}
    u_energy = j*j-var.sum(0)
    panels["source_top1pct_J"] = np.argsort(-u_energy, kind="stable")[:max(1, len(j)//100)]
    for marker in ("ZBTB16", "FKBP5"):
        hits = np.flatnonzero(genes == marker)
        if len(hits):
            panels[marker] = hits
    return genes, jj, preds, acute, dict(b0=b0,b1=b1,j=j,weight=wj,stable=stable,
               min_j=min_j,max_j=max_j,source_groups=groups), panels


def arm_rows(history, action, units):
    names = np.unique(units)
    rows = np.array([[np.flatnonzero((units==u)&(history==h)&(action==a)).item()
                      for h,a in ((0,0),(0,1),(1,1))] for u in names])
    if len(names)!=5 or rows.size!=len(units) or len(np.unique(rows))!=15:
        raise ValueError("Unexpected three-arm vial registration")
    return names, rows


def predicted(source, acute, calibration):
    # Calibration receives only the two naive arms of the other four vials.
    a = calibration[:,1].mean(0)-calibration[:,0].mean(0)
    slope = max(0., float(a@acute/max(acute@acute, 1e-15)))
    out = {mode+"_"+label: gain*v for mode,gain in (("raw",1.),("cal",slope))
           for label,v in source.items() if label!="zero"}
    out.update(zero=source["zero"], naive_transfer=slope*acute)
    return out, slope


def run(source, target, out, verify_only):
    with np.load(target,allow_pickle=False) as f:
        target_genes = f["gene"].astype(str)
        if len(np.unique(target_genes))!=len(target_genes):
            raise ValueError("The target RNA panel must have unique symbols")
        names,rows = arm_rows(f["history"],f["action"],f["unit"].astype(str))
        target_y=f["expression"]
    genes,jj,src,acute,model,subsets = source_model(source,target_genes)
    y=np.asarray(target_y[np.ix_(rows.reshape(-1),jj)],float).reshape(5,3,-1)
    if not np.isfinite(y).all():
        raise ValueError("Incomplete processed RNA in the declared platform universe")
    out.mkdir(parents=True,exist_ok=True)
    loss={}; panels_meta={k:len(ids) for k,ids in subsets.items()}
    scale={}; hormone={};rows_out=[]
    for i,name in enumerate(names):
        tr=np.arange(len(names))!=i
        allowed=y[tr,:2].copy()
        preds, gain=predicted(src,acute,allowed)
        safe=y.copy()
        safe[:,2]=np.nan
        safe[i]=np.nan
        other, gain2=predicted(src,acute,safe[tr,:2])
        assert gain==gain2
        for k in preds: np.testing.assert_array_equal(preds[k],other[k])
        # An explicitly separate budget in which the other four repeat-Dex arms are revealed.
        trained_history=y[tr,2]-y[tr,1]
        preds["seen_route_direct"]=trained_history.mean(0)
        truth=y[i,2]-y[i,1]
        naive=y[i,1]-y[i,0]
        state=np.array([[0.,0.,0.],[1.,0.,0.]])
        for h,s in enumerate(state):
            for a in (0,1):
                velocity=np.array([0.,float(a),float(a)*s[0]])
                end=s+velocity
                np.testing.assert_allclose((s+.25*velocity)+.75*velocity,end)
                # Reference continuation in the three source coordinates (history, exposure, interaction).
                for label,w in (("full", np.ones_like(model["j"])),("supported_interaction",model["stable"])):
                    v=end[0]*model["b0"] + end[1]*acute + end[2]*model["j"]*w
                    if h==1 and a==1:np.testing.assert_allclose(v-acute,src[label],rtol=1e-10,atol=1e-13)
        features=dict(genes=genes,target_columns=jj,target_register=rows,held=np.array(i),scale=gain,
                      legal_calibration_rows=rows[tr,:2],cut=state,truth=truth,naive=naive,acute=acute,**model)
        features.update({"pred_"+k:v for k,v in preds.items()})
        path=out/f"vial_{name}.npz"
        if verify_only:
            with np.load(path,allow_pickle=False) as saved:
                if set(saved.files)!=set(features):raise AssertionError("Missing archived array")
                for k,v in features.items():np.testing.assert_array_equal(saved[k],v)
        else:
            np.savez_compressed(path,**features)
        scale[str(name)]=gain
        for panel,sel in subsets.items():
            if not len(sel):continue
            for method,pred in preds.items():
                target_delta=naive if method=="naive_transfer" else truth
                v=float(np.mean((target_delta[sel]-pred[sel])**2))
                loss.setdefault(panel,{}).setdefault(method,{})[str(name)]=v
                rows_out.append((name,panel,method,v))
            if panel in ("ZBTB16","FKBP5"):
                k=sel.item()
                hormone.setdefault(panel,{})[str(name)]=dict(target_history=float(truth[k]),
                    target_naive=float(naive[k]),source_vehicle_history=float(model["b0"][k]),
                    source_dex_history=float(model["b1"][k]),source_naive=float(acute[k]),
                    source_double_difference=float(model["j"][k]),safe_prediction=float(preds["cal_supported_interaction"][k]))
    rmse={p:{m:float(np.sqrt(np.mean(list(v.values())))) for m,v in row.items()} for p,row in loss.items()}
    summary=dict(source_sha256=digest(source),target_sha256=digest(target),vials=names.tolist(),
                 genes=panels_meta,calibration=scale,markers=hormone,rmse=rmse,by_vial_mse=loss,
                 scope="All repeat-Dex target arrays hidden during scale fitting. Unit is one vial from the same HPC line. Seen-route direct has four extra labeled vials. Naive transfer predicts a distinct contrast. Target gene coverage was determined by the authors' whole-study preprocessing.")
    if verify_only:
        assert json.loads((out/"summary.json").read_text())==summary
        verify=dict(passed=True,checked_folds=len(names),checked_small_scores=len(rows_out),
                    calibration_uses_only_naive_rows=True,replayed_all_forecasts=True,
                    support="No recovered vehicle after prior Dex in GSE119843; measured same-suffix history comparison only.")
        (out/"verification.json").write_text(json.dumps(verify,indent=2)+"\n")
    else:
        with (out/"scores.csv").open("w",newline="") as f:
            writer=csv.writer(f);writer.writerow(["vial","panel","method","mse"]);writer.writerows(rows_out)
        (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("source","target","out"):parser.add_argument("--"+key,type=Path,required=True)
    parser.add_argument("--verify-only",action="store_true")
    run(**vars(parser.parse_args()))
