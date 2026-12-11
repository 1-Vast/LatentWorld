"""Assimilate returned sibling-well responses and continue the recovered CHLA population state."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import transfer as base
from suffix_transfer import add_scores


def unpack(fold, name):
    return {k:fold["w_"+name+"_"+k] for k in ("mean","scale","bias","coef")}


def pack(store, prefix, model):
    store.update({prefix+"_"+k:v for k,v in model.items()})


def future_branch(d,z0,raw0,z1,raw_all,y,tr,te,a,field,midreader,states,forward,store):
    phase,line = d["phase"],d["lineage"]
    lookup = {str(k):i for i,k in enumerate(d["samples"])}
    nxt = np.array([lookup.get(f"{base.STAGES[int(p)+1]}.{int(g)}",-1) if p+1 < len(base.STAGES) else -1
                    for p,g in zip(phase,line)])
    pos = np.flatnonzero(nxt[te] >= 0)
    rows, targets = te[pos], nxt[te[pos]]
    cycle = np.unique(phase[te]//2).item()
    next_cycle = (phase[tr]+1)//2
    safe = next_cycle < cycle if forward else next_cycle != cycle
    train = tr[(nxt[tr] >= 0) & safe]
    supported = len(np.unique(line[train])) >= 2
    store.update(future_rows=rows,future_target_ids=targets,future_direct_train=train,
                 future_direct_supported=np.array(supported))
    if not len(rows):
        return []
    p = phase[rows]+1
    truth_z, truth_rna = d["static_z"][targets], raw_all[targets]
    store.update(future_truth_z=truth_z,future_truth_rna=truth_rna,future_phase=p)
    predictions = {}
    for name,state in states.items():
        z = base.propagate(state[pos],p,field)
        predictions[name] = z,base.apply(midreader,z)
    for name in ("open","update"):
        z = states[name][pos]
        predictions["hold_"+name] = z,base.apply(midreader,z)
    predictions["hold_source"] = z0[rows],raw0[rows]
    if supported:
        blocks = direct_blocks(z0,raw0,y[:,a],phase,"source_a")
        # Allocate labels only at eligible training rows. Each output has its own ridge column.
        target = np.zeros((len(phase),raw_all.shape[1]+z0.shape[1]))
        target[train] = np.column_stack((raw_all[nxt[train]],d["static_z"][nxt[train]]))
        model = base.direct_fit(blocks,target,line,train,.1)
        pack(store,"future_direct",model)
        value = base.direct_predict(model,blocks,rows)
        predictions["direct"] = value[:,raw_all.shape[1]:],value[:,:raw_all.shape[1]]
    assert not set(targets) & set(np.r_[d["start"][tr],d["mid"][tr],nxt[train]])
    records = []
    for name,(z,expr) in predictions.items():
        store["future_"+name+"_z"] = z
        store["future_"+name+"_rna"] = expr
        for j,r in enumerate(rows):
            records.append(dict(row=int(r),lineage=int(line[r]),phase=int(phase[r]),target_phase=int(p[j]),
                target_sample=int(targets[j]),seen_as_train_source=False,seen_as_train_target=False,
                stage_seen_as_train_source=bool(np.any(phase[tr]-1 == p[j])),
                stage_seen_as_train_target=bool(np.any(phase[tr] == p[j])),
                stage_seen_as_direct_target=bool(np.any(phase[train]+1 == p[j])),
                direct_supported=bool(supported),direct_train_edges=int(len(train)),
                method=name,rna_mse=float(np.mean((expr[j]-truth_rna[j])**2)),
                state_mse=float(np.mean((z[j]-truth_z[j])**2))))
    return records


def direct_blocks(z0, raw0, observed, phase, kind):
    parity = (phase % 2)[:,None]
    if kind == "a_only":
        return [observed, base.context(phase), observed*parity]
    assert kind == "source_a"
    return [raw0,z0,observed,base.context(phase),raw0*parity,z0*parity,observed*parity]


def crossfit(d, z0, z1, y, tr):
    ph, lin = d["phase"], d["lineage"]
    mid = np.empty_like(z1[tr])
    pred = np.empty_like(y[tr])
    for g in np.unique(lin[tr]):
        held = lin[tr] == g
        learn, val = tr[~held], tr[held]
        assert not set(lin[learn]) & set(lin[val])
        field = base.train_field(z0,z1,ph,lin,learn)
        reader = base.fit(base.conditioned(z1[learn],ph[learn]), y[learn],
                          base.unit_weights(lin[learn]), .1)
        mid[held] = base.propagate(z0[val],ph[val],field)
        pred[held] = base.apply(reader,base.conditioned(mid[held],ph[val]))
    return mid,pred


def gain_fit(e, target, line):
    """Through-origin ridge gives exactly zero correction for an absent innovation."""
    w = base.unit_weights(line)
    scale = np.sqrt(w @ (e**2))
    scale[scale < 1e-7] = 1.
    scale *= np.sqrt(e.shape[1])
    x = e/scale
    gram = x.T @ (w[:,None]*x)
    cross = x.T @ (w[:,None]*target)
    k = np.linalg.solve(gram+.1*np.eye(x.shape[1]),cross)
    # Solve the equivalent weighted dual and check the complete linear map.
    xw = np.sqrt(w)[:,None]*x
    dual = xw.T @ np.linalg.solve(xw@xw.T+.1*np.eye(len(w)),np.sqrt(w)[:,None]*target)
    np.testing.assert_allclose(k,dual,rtol=1e-8,atol=1e-10)
    return dict(scale=scale,coef=k)


def read(state,phase,reader):
    return base.apply(reader,base.conditioned(state,phase))


def update_states(open_mid, forecast_a, obs_a, gain, donor):
    innovation = obs_a - forecast_a
    correction = (innovation/gain["scale"]) @ gain["coef"]
    return {"open":open_mid, "update":open_mid+correction, "swap":open_mid+correction[donor]}


def panel(d,z0,z1,raw0,raw_all,y,tr,te,a,b,fold,cross_mid,cross_y,forward):
    phase, line = d["phase"], d["lineage"]
    field,reader,midreader = [unpack(fold,k) for k in ("field","decoder","midreader")]
    open_mid = base.propagate(z0[te],phase[te],field)
    forecast = read(open_mid,phase[te],reader)
    np.testing.assert_allclose(open_mid,fold["mid_pred_z"],atol=1e-9)
    np.testing.assert_allclose(forecast,fold["open"],atol=1e-9)
    donor = np.array([np.flatnonzero((phase[te]==p)&(line[te]!=g)).item()
                      for p,g in zip(phase[te],line[te])])
    np.testing.assert_array_equal(te[donor],fold["donor"])
    train_e = y[np.ix_(tr,a)]-cross_y[:,a]
    gain = gain_fit(train_e,z1[tr]-cross_mid,line[tr])
    observed = y[np.ix_(te,a)]
    states = update_states(open_mid,forecast[:,a],observed,gain,donor)
    # This counterfactual touches every held target drug and leaves the actual A observations intact.
    poisoned = y.copy()
    poisoned[np.ix_(te,b)] = 1e4+np.arange(len(te))[:,None]+np.arange(len(b))
    replay = update_states(open_mid,forecast[:,a],poisoned[np.ix_(te,a)],gain,donor)
    for key in states:
        np.testing.assert_array_equal(states[key],replay[key])
    zero = update_states(open_mid,forecast[:,a],forecast[:,a],gain,donor)
    np.testing.assert_array_equal(zero["update"],open_mid)
    states["restart"] = z1[te]
    pred = {k:read(v,phase[te],reader)[:,b] for k,v in states.items()}
    real_rna = raw_all[d["mid"][te]]
    truth = y[np.ix_(te,b)]
    store = dict(train=tr,test=te,donor=te[donor],a=a,b=b,truth=truth,observed_a=observed,
                 a_technical_values=d["replicates"][te][:,a], forecast_a=forecast[:,a],
                 crossfit_train_mid=cross_mid,crossfit_train_forecast_a=cross_y[:,a],
                 train_mid_residual=z1[tr]-cross_mid,train_innovation=train_e,
                 origin=z0[te], true_mid=z1[te], true_mid_rna=real_rna)
    pack(store,"gain",gain)
    for key,m in (("field",field),("reader",reader),("midreader",midreader)):
        pack(store,key,m)
    # Let A correct B directly through an equally cross-fitted residual regression.
    bypass = gain_fit(train_e,y[np.ix_(tr,b)]-cross_y[:,b],line[tr])
    pred["bypass"] = forecast[:,b]+((observed-forecast[:,a])/bypass["scale"]) @ bypass["coef"]
    pack(store,"bypass",bypass)
    for kind in ("a_only","source_a"):
        x = direct_blocks(z0,raw0,y[:,a],phase,kind)
        model = base.direct_fit(x,y[:,b],line,tr,.1)
        label = "direct_"+kind
        pred[label] = base.direct_predict(model,x,te)
        # Keep the fit and test call independent of held B after replacement.
        alt_x = direct_blocks(z0,raw0,poisoned[:,a],phase,kind)
        alt = base.direct_fit(alt_x,poisoned[:,b],line,tr,.1)
        np.testing.assert_array_equal(pred[label],base.direct_predict(alt,alt_x,te))
        pack(store,label,model)
    rna_losses = []
    for name,state in states.items():
        rna = base.apply(midreader,state)
        store[name+"_z"] = state
        store[name+"_rna"] = rna
        for i,row in enumerate(te):
            rna_losses.append(dict(row=int(row),lineage=int(line[row]),phase=int(phase[row]),
                method=name,rna_mse=float(np.mean((rna[i]-real_rna[i])**2)),
                state_mse=float(np.mean((state[i]-z1[row])**2))))
    for name,x in pred.items():
        store[name+"_b"] = x
    future = future_branch(d,z0,raw0,z1,raw_all,y,tr,te,a,field,midreader,states,forward,store)
    return store,pred,rna_losses,future


def state_scores(frame):
    if frame.empty:
        return {}
    scores = {}
    for k,vals in frame.groupby("method"):
        by_unit = vals.groupby(["lineage","phase"])[["rna_mse","state_mse"]].mean()
        by_line = by_unit.groupby(level=0).mean()
        scores[k] = dict(
            rna_rmse=float(np.sqrt(by_line.rna_mse.mean())),
            state_rmse=float(np.sqrt(by_line.state_mse.mean())),
            n_lineages=int(len(by_line)),n_lineage_stages=int(len(by_unit)),
            lineages={str(g):dict(rna_rmse=float(np.sqrt(row.rna_mse)),
                                  state_rmse=float(np.sqrt(row.state_mse))) for g,row in by_line.iterrows()})
    return scores


def score_panel(folder,windows,pairs,middle,later,d):
    # add_scores scores the screen only; attach the separately measured RNA MSE for the parent summary.
    mid = pd.DataFrame(middle)
    windows = pd.DataFrame(windows,columns=["method","lineage","phase","menu_mse","branch_mse","unused"])
    windows.drop(columns=["unused"],inplace=True)
    by_mid = mid.groupby(["method","lineage","phase"]).rna_mse.mean()
    windows["rna_mid_mse"] = [by_mid.get((m,i,j),np.nan) for m,i,j in zip(windows.method,windows.lineage,windows.phase)]
    summary = base.summarized(list(windows.itertuples(index=False,name=None)),pairs,d)
    windows.to_csv(folder/"b_window_losses.csv",index=False)
    pd.DataFrame(pairs,columns=["method","left","right","phase","interaction_mse"]).to_csv(folder/"b_paired_losses.csv",index=False)
    mid.to_csv(folder/"middle_losses.csv",index=False)
    future = pd.DataFrame(later)
    future.to_csv(folder/"future_losses.csv",index=False)
    summary["middle"] = state_scores(mid)
    summary["future"] = {"all":state_scores(future)}
    if not future.empty:
        summary["future"]["direct_comparable"] = state_scores(future[future.direct_supported])
        coverage = future[future.method == "open"]
        units = coverage[["lineage","phase","target_phase"]].drop_duplicates()
        summary["future"]["coverage"] = dict(
            fold_windows=len(coverage),unique_lineage_windows=len(units),physical_lineages=int(units.lineage.nunique()),
            unique_target_phases=sorted(map(int,units.target_phase.unique())),
            direct_qualified_fold_windows=int(coverage.direct_supported.sum()),
            next_stage_seen_as_training_source_fold_windows=int(coverage.stage_seen_as_train_source.sum()),
            next_stage_seen_as_training_destination_fold_windows=int(coverage.stage_seen_as_train_target.sum()),
            next_stage_seen_as_direct_target_fold_windows=int(coverage.stage_seen_as_direct_target.sum()),
            same_sample_in_training=0)
    else:
        summary["future"]["coverage"] = {"fold_windows":0,"unique_lineage_windows":0}
    (folder/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
    return summary


def run(d,source,out,forward):
    mode = "past_only" if forward else "leave_lineages_and_cycle"
    folders = [out/mode/name for name in ("even_to_odd","odd_to_even")]
    for folder in folders:
        folder.mkdir(parents=True,exist_ok=True)
    z0, z1 = d["static_z"][d["start"]], d["static_z"][d["mid"]]
    raw_all = d["rna"][:,d["observed"]].astype(float)
    raw0 = raw_all[d["start"]]
    y = d["replicates"].mean(axis=2)
    actions = np.arange(y.shape[1])
    windows,pairs,middle,later = ([[],[]] for _ in range(4))
    count = 0
    for i,(tr,te) in enumerate(base.folds(d,forward)):
        path = source/mode/f"fold_{i:03d}.npz"
        with np.load(path,allow_pickle=False) as archive:
            needed = ("train","test","donor","mid_pred_z","open")
            fold = {k:archive[k] for k in archive.files if k in needed or k.startswith(("w_field_","w_decoder_","w_midreader_"))}
        np.testing.assert_array_equal(tr,fold["train"])
        np.testing.assert_array_equal(te,fold["test"])
        cross_mid,cross_y = crossfit(d,z0,z1,y,tr)
        for k,folder in enumerate(folders):
            a,b = actions[k::2],actions[1-k::2]
            detail,pred,rna,future = panel(d,z0,z1,raw0,raw_all,y,tr,te,a,b,fold,cross_mid,cross_y,forward)
            np.savez_compressed(folder/f"fold_{i:03d}.npz",**detail)
            add_scores(te,d,detail["truth"],pred,windows[k],pairs[k])
            middle[k].extend(dict(fold=i,**rec) for rec in rna)
            later[k].extend(dict(fold=i,**rec) for rec in future)
        count += 1
    if not count:
        return {"folds":0}
    return {"folds":count,**{f.name:score_panel(f,windows[k],pairs[k],middle[k],later[k],d)
                              for k,f in enumerate(folders)}}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    inputs = args.run/"populations.npz"
    with np.load(inputs,allow_pickle=False) as src:
        d = {k:src[k] for k in ("lineage","phase","samples","static_z","replicates","action_id",
                                 "action_concentration","start","mid","observed","rna")}
    assert d["replicates"].shape == (36,48,3) and len(np.unique(d["lineage"])) == 7
    np.testing.assert_array_equal(d["action_id"],np.unique(d["action_id"]))
    args.out.mkdir(parents=True,exist_ok=True)
    result = {"population_sha256":base.sha(inputs),"actions":d["action_id"].tolist(),
              "numeric_concentrations":d["action_concentration"].tolist(),
              "selection":"alternating action columns, both directions","ridge":.1,"state_dimension":8,
              "rna_axes":int(d["observed"].sum()),"observation":"three technical wells per A action"}
    for name,forward in (("leave_lineages_and_cycle",False),("past_only",True)):
        result[name] = run(d,args.run,args.out,forward)
        print(name,result[name]["folds"],flush=True)
    (args.out/"summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (args.out/"verification.json").write_text(json.dumps(dict(verified=True,
        checks=["archived physical folds, predictions, donor matches",
                "all outer training innovations from whole-lineage exclusion",
                "weighted primal and dual gain equality", "zero innovation reproduces open state",
                "replacement of held B leaves predictive update and direct fits identical",
                "explicit action-pair and double contrasts", "future raw sample absent from all training targets"],
        folds={k:result[k]["folds"] for k in ("leave_lineages_and_cycle","past_only")}),indent=2)+"\n")


if __name__ == "__main__":
    main()
