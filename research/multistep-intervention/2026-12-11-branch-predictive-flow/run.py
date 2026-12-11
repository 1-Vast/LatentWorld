"""CHLA-9. Align one predicted recovery state to measured lineage-by-action contrasts."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def pack(out, name, model):
    out.update({name+"_"+k: v for k, v in model.items()})


def cx(z, p):
    return torch.cat((z, (p % 2)[:, None], (p / 10)[:, None], z * (p % 2)[:, None]), 1)


def transform(x, m):
    return (x - m["mean"]) / m["scale"] @ m["coef"] + m["bias"]


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float64)


def same_stage_pairs(phase):
    blocks = [list(itertools.combinations(np.flatnonzero(phase == p), 2)) for p in np.unique(phase)]
    blocks = [b for b in blocks if b]
    pairs = np.array([v for b in blocks for v in b], dtype=int).reshape(-1, 2)
    weights = np.array([1 / (len(blocks)*len(b)) for b in blocks for _ in b])
    return pairs, weights


def drug_center(v):
    return v - v.mean(dim=1, keepdim=True)


def train_field(base, origin, cut, phase, y, lin, initial, reader, paired):
    # Both objectives start at the same measured-edge CFM fit and see the same endpoints.
    x, v, p, target, w = map(tensor, (origin, cut-origin, phase, y, base.unit_weights(lin)))
    model = {k: tensor(a).clone() for k, a in initial.items()}
    readout = {k: tensor(a) for k, a in reader.items()}
    beta = model["coef"].requires_grad_()
    bias = model["bias"].requires_grad_()
    optimizer = torch.optim.Adam((beta,bias), lr=.012)
    vel_scale = (w @ v.square().mean(1)).clamp_min(1e-6)
    yscale = (w @ (target-w@target).square().mean(1)).clamp_min(1e-6)
    pairs, weights = same_stage_pairs(phase)
    if len(pairs):
        i,j = pairs.T
        pairw = tensor(weights)
        diff = drug_center(target[i]-target[j])
        pscale = (pairw @ diff.square().mean(1)).clamp_min(.01 * yscale)
    nodes, q = np.polynomial.legendre.leggauss(3)
    path = torch.cat([cx(x + t*v,p) for t in (nodes+1)/2])
    ww = torch.cat([u*w for u in q/2])
    v3 = v.repeat((3,1))
    trace = []
    for _ in range(80):
        optimizer.zero_grad()
        vf = transform(path,model)
        flow_loss = (ww @ (vf-v3).square().mean(1)) / vel_scale
        z = x
        for _ in range(4):
            half = z + .125*transform(cx(z,p),model)
            z = z + .25*transform(cx(half,p),model)
        pred = transform(cx(z,p),readout)
        endpoint = (w @ (pred-target).square().mean(1)) / yscale
        branch = torch.zeros((), dtype=x.dtype)
        if len(pairs):
            branch = (pairw @ (drug_center(pred[i]-pred[j])-diff).square().mean(1)) / pscale
        penalty = .01*(beta.square().mean()+bias.square().mean()) / vel_scale
        loss = flow_loss+endpoint+penalty+int(paired)*branch
        loss.backward()
        optimizer.step()
        trace.append([float(a.detach()) for a in (flow_loss,endpoint,branch,penalty)])
    return {k:a.detach().numpy().copy() for k,a in model.items()}, np.array(trace)


def marker_indices(rna, ph, line, tr, symbols):
    w = np.sqrt(base.unit_weights(line[tr]))[:,None]
    residual = rna[tr].copy()
    for p in np.unique(ph[tr]):
        sel = ph[tr]==p
        residual[sel] -= np.average(residual[sel], axis=0, weights=w[sel,0]**2)
    var = np.sum((residual*w)**2, axis=0)
    candidates = np.flatnonzero(~np.char.startswith(symbols.astype(str),"MT-"))
    return candidates[np.argsort(-var[candidates],kind="stable")[:8]]


def gain_fit(e, delta, w):
    scale = np.sqrt(w@e**2)
    scale[scale < 1e-7] = 1.
    x = e/(scale*np.sqrt(e.shape[1]))
    coef = np.linalg.solve(x.T@(w[:,None]*x)+.1*np.eye(x.shape[1]), x.T@(w[:,None]*delta))
    return {"scale":scale*np.sqrt(e.shape[1]), "coef":coef}


def direct_branch(blocks, y, line, phase, tr, te, store, label):
    # Kernel ridge with the same factual labels + within-phase signed branch contrasts.
    # Fit an unpenalized intercept. Centering drug columns commutes with row regression.
    q = base.unit_weights(line[tr])
    support = np.r_[tr,te]
    kernel = np.zeros((len(support),len(tr)))
    for k, block in enumerate(blocks):
        mu = q@block[tr]
        sd = np.sqrt(q@(block[tr]-mu)**2)
        sd[sd < 1e-7] = 1.
        sd *= np.sqrt(len(blocks)*block.shape[1])
        u = (block[support]-mu)/sd
        kernel += u@u[:len(tr)].T
        store[f"{label}_mean{k}"],store[f"{label}_scale{k}"] = mu,sd
    target = y[tr]
    avg = q@target
    center = target-target.mean(1,keepdims=True)
    pairs,pairw = same_stage_pairs(phase[tr])
    normal = np.diag(q)
    if len(pairs):
        i,j = pairs.T
        diff = center[i]-center[j]
        ys = max(np.mean(q@(target-avg)**2),1e-6)
        ps = max(np.mean(pairw@diff**2),.01*ys)
        D = np.eye(len(tr))[i]-np.eye(len(tr))[j]
        normal += ys/ps*(D.T@(pairw[:,None]*D))
    # Centered kernel uses q-centred features; differences have zero coefficient sum.
    def solve(W,Y):
        return np.linalg.solve(W@kernel[:len(tr)]+.1*np.eye(len(tr)), W@Y)
    dual = solve(normal,center-q@center)+solve(np.diag(q),(target-avg).mean(1,keepdims=True))
    store[label+"_dual"],store[label+"_bias"] = dual,avg
    return avg + kernel[len(tr):]@dual


def next_measurement(d, te):
    lookup = {str(v):i for i,v in enumerate(d["samples"])}
    ids = [lookup.get(f"{base.STAGES[p+1]}.{l}", -1) if p+1<len(base.STAGES) else -1
           for p,l in zip(d["phase"][te],d["lineage"][te])]
    ids = np.array(ids,dtype=int)
    return np.flatnonzero(ids>=0), ids[ids>=0]


def fold(d, tr, te, forward):
    ph,lin = d["phase"],d["lineage"]
    z = d["static_z"].astype(float)
    raw = d["rna"][:,d["observed"]].astype(float)
    src,mid = d["start"],d["mid"]
    x,t = z[src],z[mid]
    r0,rm = raw[src],raw[mid]
    y = d["replicates"].mean(2)
    w = base.unit_weights(lin[tr])
    panel = marker_indices(rm,ph,lin,tr,d["symbols"][d["observed"]])
    initial = base.train_field(x,t,ph,lin,tr)
    read = base.fit(base.conditioned(t[tr],ph[tr]),y[tr],w,.1)
    rna_reader = base.fit(np.vstack((x[tr],t[tr])),np.vstack((r0[tr],rm[tr])),np.tile(w/2,2),.1)
    donor = np.array([np.flatnonzero((ph[te]==ph[i])&(lin[te]!=lin[i])).item() for i in te])
    trpairs,pairw = same_stage_pairs(ph[tr])
    pos,nxt = next_measurement(d,te)
    assert not set(nxt) & set(np.r_[mid[tr],src[tr]])
    out = dict(train=tr,test=te,donor=te[donor],train_pair_rows=tr[trpairs],train_pair_weights=pairw,
               lineage=lin[te],phase=ph[te],source_sample=src[te],mid_sample=mid[te],origin_z=x[te],
               actual_mid_z=t[te],truth=y[te],replicates=d["replicates"][te],truth_minus_dmso=y[te]-1.,
               panel_gene=d["genes"][d["observed"]][panel],panel_symbol=d["symbols"][d["observed"]][panel],
               panel_measured=rm[np.ix_(te,panel)],future_rows=te[pos],future_sample=nxt,
               future_truth_z=z[nxt],future_truth_rna=raw[nxt],actual_mid_rna=rm[te],
               action_id=d["action_id"],action_concentration=d["action_concentration"])
    for key,m in (("initial",initial),("reader",read),("rna_reader",rna_reader)):
        pack(out,key,m)
    preds = {}
    for tag,paired in (("plain",False),("branch",True)):
        field,trace = train_field(base,x[tr],t[tr],ph[tr],y[tr],lin[tr],initial,read,paired)
        pack(out,tag+"_field",field)
        out[tag+"_trace"] = trace
        def move(s,p):
            return base.propagate(s,p,field)
        forecast = move(x[te],ph[te])
        fitted = move(x[tr],ph[tr])
        residual = rm[np.ix_(tr,panel)] - base.apply(rna_reader,fitted)[:,panel]
        gain = gain_fit(residual, t[tr]-fitted,w)
        pack(out,tag+"_gain",gain)
        measured = out["panel_measured"]
        baseline = base.apply(rna_reader,forecast)[:,panel]
        def update(value):
            return forecast + ((value-baseline)/gain["scale"])@gain["coef"]
        states = {"open":forecast, "swap":x[te]+(forecast-x[te])[donor],
                  "skip":x[te], "update":update(measured), "swap_obs":update(measured[donor]),
                  "restart":t[te]}
        out[tag+"_forecast_panel"] = baseline
        for name,state in states.items():
            k = tag+"_"+name
            out[k+"_z"] = state
            preds[k] = base.apply(read,base.conditioned(state,ph[te]))
            if len(pos):
                future = move(state[pos],ph[te[pos]]+1)
                out["future_"+k+"_z"],out["future_"+k+"_rna"] = future,base.apply(rna_reader,future)
                out["change_"+k] = out["future_"+k+"_rna"]-base.apply(rna_reader,state[pos])
        # Query any ordering of actions from the one materialized state.
        design = base.conditioned(forecast,ph[te])
        cols = np.arange(y.shape[1])[::-1]
        alternate = (design-read["mean"])/read["scale"]@read["coef"][:,cols]+read["bias"][cols]
        np.testing.assert_allclose(alternate,preds[tag+"_open"][:,cols],rtol=1e-12,atol=1e-12)
    direct,choice,alpha,_ = base.direct(x,r0,ph,lin,y,tr,te)
    out["direct_choice"],out["direct_alpha"] = np.array(choice),np.array(alpha)
    for kind,(v,m) in direct.items():
        preds["direct_"+kind] = v
        pack(out,"direct_"+kind+"_fit",m)
    preds["direct_selected"] = direct[choice][0]
    par = (ph%2)[:,None]
    rawblocks = base.direct_inputs(x,r0,ph,"rna")
    obsblocks = rawblocks + [rm[:,panel],rm[:,panel]*par]
    matched = base.direct_fit(obsblocks,y,lin,tr,.1)
    pack(out,"direct_update_fit",matched)
    preds["direct_update"] = base.direct_predict(matched,obsblocks,te)
    for name,blocks in (("direct_branch",rawblocks),("direct_branch_update",obsblocks)):
        preds[name] = direct_branch(blocks,y,lin,ph,tr,te,out,name+"_fit")
    preds["common"] = np.array([base.unit_weights(lin[tr][ph[tr]%2==p%2])@y[tr][ph[tr]%2==p%2] for p in ph[te]])
    if len(pos):
        out["future_hold_source_rna"] = r0[te[pos]]
        out["future_hold_open_rna"] = base.apply(rna_reader,out["branch_open_z"][pos])
        out["change_truth"] = raw[nxt]-rm[te[pos]]
        out["change_zero"] = np.zeros_like(out["change_truth"])
        # Fit only fully observed training continuations whose target stage can enter this fold.
        trpos,nxt_train = next_measurement(d,tr)
        test_cycle = np.unique(ph[te]//2).item()
        target_cycle = (ph[tr[trpos]]+1)//2
        ok = target_cycle<test_cycle if forward else target_cycle!=test_cycle
        train_future = tr[trpos[ok]]
        out["future_direct_train"],out["future_direct_labels"] = train_future,nxt_train[ok]
        if len(np.unique(lin[train_future]))>=2:
            assert not set(nxt_train[ok]) & set(nxt)
            labels = np.zeros((len(ph),2*raw.shape[1]))
            labels[train_future] = np.column_stack((raw[nxt_train[ok]],rm[train_future]))
            for name,blocks in (("direct",rawblocks),("direct_update",obsblocks)):
                f = base.direct_fit(blocks,labels,lin,train_future,.1)
                pack(out,"future_"+name+"_fit",f)
                endpoint,cutoff = np.split(base.direct_predict(f,blocks,te[pos]),2,axis=1)
                out["future_"+name+"_rna"] = endpoint
                out["change_"+name] = endpoint-cutoff
    for name,v in preds.items():
        out[name] = v
    return out,preds


def experiment(d, root, forward):
    root.mkdir(parents=True,exist_ok=True)
    rows,pairs,future = [],[],[]
    folds = 0
    for tr,te in base.folds(d,forward):
        out,preds = fold(d,tr,te,forward)
        np.savez_compressed(root/f"fold_{folds:03d}.npz",**out)
        for name,v in preds.items():
            err = v-out["truth"]
            for l,p,me,be in zip(out["lineage"],out["phase"],(err**2).mean(1),base.branch_mse(err)):
                rows.append((name,int(l),int(p),me,be,np.nan))
            for p in np.unique(out["phase"]):
                i,j = sorted(np.flatnonzero(out["phase"]==p),key=lambda a:out["lineage"][a])
                pairs.append((name,int(out["lineage"][i]),int(out["lineage"][j]),int(p),base.branch_mse(err[i]-err[j])))
        for key,pred in out.items():
            if key.startswith("future_") and key.endswith("_rna") and key!="future_truth_rna":
                target = "future_truth_rna"
            elif key.startswith("change_") and key!="change_truth":
                target = "change_truth"
            else:
                continue
            for r,err in zip(out["future_rows"],(pred-out[target])**2):
                future.append((folds,key,int(d["lineage"][r]),int(d["phase"][r]),float(err.mean())))
        folds += 1
    if not folds:
        return {"folds":0}
    result = base.summarized(rows,pairs,d)
    if any(v[2]>0 for v in rows):
        result["after_shared_wt"] = base.summarized([v for v in rows if v[2]>0],
                                                   [v for v in pairs if v[3]>0],d)
    paircols = ["method","left","right","phase","interaction_mse"]
    pd.DataFrame(pairs,columns=paircols).to_csv(root/"paired_losses.csv",index=False)
    pd.DataFrame([r[:5] for r in rows],columns=["method","lineage","phase","menu_mse","branch_mse"]).to_csv(root/"window_losses.csv",index=False)
    result["folds"] = folds
    result["future_rna_rmse"] = {}
    if future:
        df = pd.DataFrame(future,columns=["fold","method","lineage","phase","mse"])
        df.to_csv(root/"future_losses.csv",index=False)
        result["future_unique_lineage_periods"] = len(df[["lineage","phase"]].drop_duplicates())
        per = df.groupby(["method","lineage","phase"]).mse.mean().groupby(["method","lineage"]).mean()
        result["future_rna_rmse"] = {k:float(np.sqrt(v)) for k,v in per.groupby("method").mean().items()}
        result["future_method_support"] = df[["method","lineage","phase"]].drop_duplicates().groupby("method").size().to_dict()
        # Restricted comparison when only some folds have a two-lineage direct fit.
        matched = df[df.fold.isin(df.loc[df.method=="future_direct_rna","fold"])]
        common = matched.groupby(["method","lineage","phase"]).mse.mean().groupby(["method","lineage"]).mean()
        result["future_direct_supported_only_rmse"] = {k:float(np.sqrt(v)) for k,v in common.groupby("method").mean().items()}
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("panel","legacy","out"):
        ap.add_argument("--"+k,type=Path,required=True)
    args = ap.parse_args()
    global base
    spec = importlib.util.spec_from_file_location("lineage_transfer",args.legacy)
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    torch.set_num_threads(1)
    with np.load(args.panel,allow_pickle=False) as loaded:
        d = {k:loaded[k] for k in loaded.files}
    assert d["replicates"].shape==(36,48,3) and len(np.unique(d["lineage"]))==7
    args.out.mkdir(parents=True,exist_ok=True)
    result = {"panel_sha256":base.sha(args.panel),"legacy_sha256":base.sha(args.legacy),
              "script_sha256":hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "source":"CHLA-9 recovered lineage, processed functional screen relative to DMSO=1",
              "clock":"one treatment and recovery episode; duration in hours unavailable"}
    for label,forward in (("leave_lineages_and_cycle",False),("past_only",True)):
        result[label] = experiment(d,args.out/label,forward)
        print(label,result[label]["folds"],flush=True)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
