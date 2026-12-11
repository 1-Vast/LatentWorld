"""Transfer external five-day polarization distributions to held-out SUM-seq routes."""
import argparse
from itertools import combinations
import json
from pathlib import Path
import unicodedata

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize

from sum_flow import cdf, cutpoints, fit_methods, load_panel
from sum_kernel import AXES, CDF, CONFIG, advance, bins, field_parts, fit, read, train_kernel, valid


COMMON = ("Th0", "Th2", "Th17", "iTreg")
METHODS = ("ordered_cross", "ordered_endpoint_only", "signed_endpoint_only", "signed_endpoint_projected",
           "bounded_endpoint_step", "full_endpoint_step", "signed_direct", "signed_projected",
           "common_effect", "direct_rbf", "direct_rbf_projected", "no_action",
           "no_history", "swap_history")
BUDGETS = ("external", "additional_target_reference")


def key(value):
    return unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode().strip().lower()


def source_cells(path, programs, source_donors=None, source_batch=None):
    with np.load(path, allow_pickle=False) as f:
        labels = f["program"].tolist()
        assert len(set(labels)) == len(labels) == len(programs)
        scores = f["score"][:, [labels.index(name) for name in programs]]
        naive = np.array([key(v) for v in f["cell_type"]]) == "naive"
        donor, history = f["donor"], np.array([key(v) for v in f["history"]])
        assert np.all(f["time_label"][naive] == "5d")
        if source_donors is not None:
            naive &= np.isin(donor, source_donors)
        if source_batch is not None:
            naive &= f["batch"] == source_batch
    ids = np.unique(donor[naive])
    expected = sorted(source_donors) if source_donors is not None else ["D1", "D2", "D3", "D4"]
    if ids.tolist() != expected or scores.shape[1] != AXES:
        raise ValueError("Source donor or program axes differ from the specified coverage")
    groups = {(d,h):scores[naive & (donor==d) & (history==key(h))] for d in ids for h in COMMON}
    if any(v.size == 0 or not np.isfinite(v).all() for v in groups.values()):
        raise ValueError("Each source donor must supply a measured distribution for every shared polarization")
    return ids, groups


def calibrate(source_anchors, target_anchors, cuts):
    # A fixed fraction of each score tie enters the event. This matches the
    # target probability exactly for the equally weighted source anchor mixture.
    probs = np.mean([cdf(v,cuts).reshape(AXES,3) for v in target_anchors],axis=0)
    pool = np.concatenate(source_anchors)
    weights = np.concatenate([np.full(len(v),1./(len(source_anchors)*len(v))) for v in source_anchors])
    thresholds, ties = np.empty_like(probs), np.empty_like(probs)
    for axis in range(AXES):
        vals, inv = np.unique(pool[:,axis],return_inverse=True)
        prob = np.bincount(inv,weights=weights,minlength=len(vals))
        cum = np.cumsum(prob)
        cum /= cum[-1]
        where = np.searchsorted(cum,probs[axis],side="left").clip(0,len(cum)-1)
        left = np.r_[0.,cum[:-1]][where]
        thresholds[axis] = vals[where]
        ties[axis] = ((probs[axis]-left)/(cum[where]-left)).clip(0.,1.)
    return thresholds, ties, probs


def mapped_cdf(scores, thresholds, ties):
    v = scores[:,:,None]
    return ((v<thresholds).mean(0)+ties*(v==thresholds).mean(0)).ravel()


def bounded_step(source, goal, parts):
    x = np.einsum("...i,kij,jc->...ck", source, parts, CDF).reshape(-1, len(parts))
    y = goal.ravel()
    gram = x.T @ x / len(x) + (.001 / len(parts)) * np.eye(len(parts))
    rhs = x.T @ y / len(x)
    diagonal = -parts.diagonal(axis1=1, axis2=2).T
    optimum = minimize(lambda w: .5*w @ gram @ w - rhs @ w, np.full(len(parts), .15),
                       jac=lambda w: gram @ w - rhs, method="SLSQP", bounds=Bounds(0., np.inf),
                       constraints=LinearConstraint(diagonal, 0., 1.), options={"ftol": 1e-12})
    if not optimum.success:
        raise RuntimeError(optimum.message)
    increment = np.einsum("k,kij->ij", optimum.x, parts)
    matrix = np.eye(4) + increment
    assert np.min(matrix) >= -1e-10
    np.testing.assert_allclose(matrix.sum(-1), 1., atol=1e-12)
    return matrix, increment


def train(allowed, train_donors, full, cuts):
    shape = len(train_donors),len(full),AXES,3
    arms = [np.stack([cdf(allowed[d,h,a][1],cuts) for d in train_donors for h in full]).reshape(shape)
            for a in (0,1)]
    start, end = arms
    x = bins(start).reshape(*shape[:2],AXES,4)
    delta = end-start
    ridx = list(range(len(full)))
    params = {}
    for m in ("ordered_cross","signed_direct"):
        params[m],params[m+"_q"] = fit(x,delta,ridx,CONFIG[m])
    source = x[::-1]
    # e = x(K-I)C - (measured_endpoint - xC) = xKC - measured_endpoint.
    # The response label here uses only the other donor's stimulated endpoint.
    end_goal = end-read(source).reshape(shape)
    op = [train_kernel(source[:,:,j],end_goal[:,:,j],"ordered",.001,False) for j in range(AXES)]
    params["ordered_endpoint_only"],params["ordered_endpoint_only_q"] = map(np.stack,zip(*op))
    op = [train_kernel(source[:,:,j],end_goal[:,:,j],"signed",.001,False) for j in range(AXES)]
    params["signed_endpoint_only"],params["signed_endpoint_only_q"] = map(np.stack,zip(*op))
    eye = np.eye(4)
    dense_parts = np.stack([eye[:,i:i+1] @ (eye[j:j+1] - eye[i:i+1])
                            for i in range(4) for j in range(4) if i != j])
    for name, parts in (("bounded_endpoint_step",field_parts("signed")), ("full_endpoint_step",dense_parts)):
        op = [bounded_step(source[:,:,j],end_goal[:,:,j],parts) for j in range(AXES)]
        params[name],params[name+"_increment"] = map(np.stack,zip(*op))
    params["common_effect"] = delta.mean((0,1)).ravel()
    rbf = fit_methods(start.mean(0).reshape(len(full),-1),delta.mean(0).reshape(len(full),-1),ridx)["direct_rbf"]
    for nm in ("ordered_cross","ordered_endpoint_only"):
        assert np.min(params[nm])>=-1e-10
        np.testing.assert_allclose(params[nm].sum(-1),1.,atol=1e-11)
    return params,rbf


def forecasts(state, flat, params, rbf):
    output = []
    for m in METHODS:
        initial = state
        if m == "no_history":
            initial = np.stack((flat,flat))
        elif m == "swap_history":
            initial = state[::-1]
        ref = read(initial)
        if m == "common_effect":
            end = ref + params["common_effect"]
        elif m.startswith("direct_rbf"):
            end = ref+np.stack([rbf.branch(row) for row in ref])
        elif m == "no_action":
            end = ref
        else:
            kernel = {"signed_projected":"signed_direct", "signed_endpoint_projected":"signed_endpoint_only",
                      "no_history":"ordered_cross",
                      "swap_history":"ordered_cross"}.get(m,m)
            end = read(advance(initial,params[kernel]))
        if m.endswith("_projected"):
            end = valid(end)
        output.append(np.stack([ref,end],axis=1))
    return np.stack(output)


def metrics(pred, truth):
    err = pred-truth
    branch = err[:,:,1]-err[:,:,0]
    hist = err[:,0]-err[:,1]
    y = truth[:,0,1]-truth[:,0,0]-truth[:,1,1]+truth[:,1,0]
    p = pred[:,0,1]-pred[:,0,0]-pred[:,1,1]+pred[:,1,0]
    norm = np.sqrt(np.mean(y*y)*np.mean(p*p))
    rmse = lambda a:float(np.sqrt(np.mean(a*a)))
    return dict(double_rmse=rmse(p-y),branch_rmse=rmse(branch),rest_history_rmse=rmse(hist[:,0]),
                stim_history_rmse=rmse(hist[:,1]),double_cosine=float(np.mean(p*y)/norm) if norm>1e-12 else None)


def run(target, source_file, out, sources=None, source_batch=None):
    with np.load(target,allow_pickle=False) as p:
        programs = p["program"].tolist()
    donors,histories,cells = load_panel(target)
    source_donors,src = source_cells(source_file,programs,sources,source_batch)
    out.mkdir(parents=True,exist_ok=True)
    indices = {h:histories.tolist().index(h) for h in COMMON}
    assert len(donors)==3 and len(histories)==6
    truth, pred, held, pairs = [],[],[],[]
    for d in range(3):
        train_donors = [t for t in range(3) if t!=d]
        for pair in combinations(COMMON,2):
            hi = [indices[h] for h in pair]
            full = [h for h in range(6) if h not in hi]
            anchors = [h for h in COMMON if h not in pair]
            # An isolated map with precisely 2 donors x 4 histories x 2 arms.
            allowed = {(t,h,a):cells[t,h,a] for t in train_donors for h in full for a in (0,1)}
            assert len(allowed)==16
            cuts = cutpoints(allowed,train_donors,full)
            sa = [src[s,h] for s in source_donors for h in anchors]
            ta = [allowed[t,indices[h],0][1] for t in train_donors for h in anchors]
            ext_cuts, tie, q = calibrate(sa,ta,cuts)
            np.testing.assert_allclose(np.mean([mapped_cdf(group,ext_cuts,tie) for group in sa],0),
                                       q.ravel(),atol=1e-11)
            external = np.stack([[mapped_cdf(src[s,h],ext_cuts,tie) for h in COMMON] for s in source_donors])
            ext_state = bins(external.mean(0))
            np.testing.assert_allclose(ext_state.sum(-1),1,atol=1e-12)
            assert ext_state.min()>-1e-11
            params,rbf = train(allowed,train_donors,full,cuts)
            query = [COMMON.index(h) for h in pair]
            strict = forecasts(ext_state[query],ext_state.mean(0),params,rbf)
            # Additional information is accessed after every strict prediction is fixed.
            ref = np.stack([[cdf(cells[t,h,0][1],cuts) for h in hi] for t in train_donors])
            target_state = bins(ref.mean(0))
            extra = forecasts(target_state,target_state.mean(0),params,rbf)
            y = np.stack([[cdf(cells[d,h,a][1],cuts) for a in (0,1)] for h in hi])
            yp = np.stack([strict,extra])
            np.savez_compressed(out/f"fold_{d}_{hi[0]}_{hi[1]}.npz",train_donors=train_donors,
                full=full,common=COMMON,anchors=anchors,source_donors=source_donors,source_cdf_by_donor=external,
                cuts=cuts,source_cuts=ext_cuts,anchor_probs=q,tie_fraction=tie,source_state=ext_state,
                target_state=target_state,pair=hi,held_donor=d,methods=METHODS,budgets=BUDGETS,
                truth=y,pred=yp,rbf_penalty=rbf.penalty,rbf_width=rbf.width,rbf_center=rbf.center,
                rbf_x=rbf.rbf_x,rbf_delta_w=rbf.delta_w,rbf_delta_bias=rbf.delta_bias,**params)
            truth.append(y); pred.append(yp); held.append(d); pairs.append(hi)
    pred,truth,held = np.stack(pred),np.stack(truth),np.array(held)
    report={"source_donors":source_donors.tolist(),"source_batch":source_batch,
            "source_coverage":{str(s):{h:int(len(src[s,h])) for h in COMMON} for s in source_donors},
            "target_donors":donors.tolist(),"histories":list(COMMON),
            "folds":len(held),"budgets":{}}
    for k,b in enumerate(BUDGETS):
        report["budgets"][b]={}
        for j,m in enumerate(METHODS):
            f=pred[:,k,j]
            report["budgets"][b][m]={"overall":metrics(f,truth),
                "by_donor":{str(lbl):metrics(f[held==d],truth[held==d]) for d,lbl in enumerate(donors)}}
    np.savez_compressed(out/"folds.npz",pred=pred,truth=truth,held=held,pair=pairs,program=programs,
                        donors=donors,histories=histories,methods=METHODS,budgets=BUDGETS)
    (out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target",type=Path,required=True)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--source-donors",nargs="+",choices=("D1","D2","D3","D4"))
    p.add_argument("--source-batch",choices=("1","2"))
    args=p.parse_args()
    run(args.target,args.source,args.out,args.source_donors,args.source_batch)
