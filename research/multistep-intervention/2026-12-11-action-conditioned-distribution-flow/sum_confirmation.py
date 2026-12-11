"""Endpoint-only ordered transport, cached-state replay and independent donor exchange."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm

import sum_flow
import sum_kernel as field
import sum_update as exchange


def endpoint_fit(starts, stimulated):
    # One common six-rate generator per program. No target donor's observed response
    # contrast, paired-reference subtraction or history-centered loss is supplied.
    inputs = starts[::-1]
    target = stimulated - inputs @ field.CDF
    fits = [field.train_kernel(inputs[:, :, j], target[:, :, j], "ordered", .001, False)
            for j in range(field.AXES)]
    return np.stack([v[0] for v in fits]), np.stack([v[1] for v in fits])


def raw_stim(cells, ds, full, cuts):
    return np.stack([[sum_flow.cdf(cells[d, h, 1][1], cuts) for h in full] for d in ds]
                    ).reshape(len(ds), len(full), field.AXES, 3)


def replay(mid, matrix, generator):
    half = np.stack([expm(q/2) for q in generator])
    step = field.advance(mid, matrix)
    twice = field.advance(field.advance(mid, half), half)
    quarter = np.stack([expm(q/4) for q in generator])
    three_quarters = np.stack([expm(q*.75) for q in generator])
    continued = field.advance(field.advance(mid, quarter), three_quarters)
    off = generator.copy()
    i = np.arange(4)
    off[:, i, i] = 0
    if off.min() < -1e-10 or matrix.min() < -1e-10 or step.min() < -1e-10:
        raise ValueError("Negative transition rate or probability")
    errors = dict(half=float(abs(twice-step).max()), quarter=float(abs(continued-step).max()),
                  rest=float(abs(field.advance(mid,np.broadcast_to(np.eye(4),matrix.shape))-mid).max()),
                  mass=float(abs(step.sum(-1)-1).max()), generator=float(abs(generator.sum(-1)).max()),
                  row_sum=float(abs(matrix.sum(-1)-1).max()))
    if max(errors.values()) > 1e-9:
        raise ValueError(f"Cached propagation audit failed: {errors}")
    return errors


def endpoint_and_replay(cells, donors, run, out):
    with np.load(run/"folds.npz", allow_pickle=False) as f:
        phases, people, pairs, truths, predictions, names = (f[k] for k in
                  ("phase","donor","pair","truth","pred","methods"))
    cache, rows, checks = {}, [], {}
    methods = ["endpoint_only","ordered_cross","ordered_nobranch","signed_direct","direct_rbf","common_effect"]
    weights = out/"endpoint"
    weights.mkdir(exist_ok=True)
    for i, (phase, d, pair) in enumerate(zip(phases, people, pairs)):
        full = tuple(h for h in range(6) if phase=="seen" or h not in pair)
        key = "_".join(map(str,[d,*full]))
        if key not in cache:
            with np.load(run/"weights"/(key+".npz"), allow_pickle=False) as saved:
                ds = [v for v in range(3) if v != d]
                cuts = saved["cuts"]
                np.testing.assert_array_equal(saved["donors"],ds)
                np.testing.assert_array_equal(saved["full"],full)
                allowed = {idx:values for idx, values in cells.items()
                           if idx[0] in ds and (idx[2]==0 or idx[1] in full)}
                np.testing.assert_allclose(sum_flow.cutpoints(allowed,ds,full), cuts, atol=0,rtol=0)
                x,_ = field.panel(allowed,ds,cuts,full)
                np.testing.assert_allclose(x,saved["train_start"],atol=1e-14)
                mid = saved["mid"]
                np.testing.assert_allclose(mid,x.mean(0),atol=1e-14)
                source = x[:, full]
                ends = raw_stim(allowed,ds,full,cuts)
                k,q = endpoint_fit(source,ends)
                checks[key] = {"endpoint_only": replay(mid,k,q)}
                for method,(kind,_,_,_) in field.CONFIG.items():
                    if kind != "signed":
                        checks[key][method] = replay(mid,saved[method+"_matrix"],saved[method+"_Q"])
                pred = field.read(field.advance(mid,k))-field.read(mid)
                parent = field.read(field.advance(mid,saved["ordered_cross_matrix"])) - field.read(mid)
                cache[key] = pred, parent, cuts
                np.savez_compressed(weights/(key+".npz"), train=ds, full=full, mid=mid, cuts=cuts,
                                    matrix=k, generator=q, stimulated=ends, cross_input=source[::-1])
        pred,parent,cuts = cache[key]
        truth = np.stack([sum_flow.cdf(cells[d,h,1][1],cuts)-sum_flow.cdf(cells[d,h,0][1],cuts) for h in pair])
        np.testing.assert_allclose(truth, truths[i],atol=1e-14)
        np.testing.assert_allclose(predictions[i,list(names).index("ordered_cross")],parent[pair],atol=1e-12)
        answers=np.stack([pred[pair], *[predictions[i,list(names).index(m)] for m in methods[1:]]])
        rows.append((str(phase),int(d),pair,truth,answers))
    np.savez_compressed(out/"endpoint_predictions.npz",phase=phases,held=people,pair=pairs,truth=truths,
                        methods=methods,pred=np.stack([row[4] for row in rows]))
    maxima={m:max(s[m] for a in checks.values() for s in a.values())
            for m in ("half","quarter","rest","mass","generator","row_sum")}
    return field.summarize(rows,methods,donors), maxima, len(checks)


def held_exchange(cells, donors, histories, out):
    methods = ["ordered_one_donor","endpoint_only","signed_direct","direct_rbf","common_effect"]
    rows, folds = [], []
    for train in range(3):
        held=[d for d in range(3) if d!=train]
        for num,query in enumerate([tuple(range(6)),*combinations(range(6),2)]):
            scheme="seen" if num==0 else "leave_two_positive"
            hs=list(query)
            full=[h for h in range(6) if num==0 or h not in query]
            allowed={idx:v for idx,v in cells.items() if idx[0]==train and (idx[2]==0 or idx[1] in full)}
            cuts=sum_flow.cutpoints(allowed,[train],full)
            x,delta=field.panel(allowed,[train],cuts,full)
            stim=raw_stim(allowed,[train],full,cuts)
            ordered,q=field.fit(x,delta,full,field.CONFIG["ordered_cross"])
            endpoint,qe=endpoint_fit(x[:,full],stim)
            signed,_=field.fit(x,delta,full,field.CONFIG["signed_direct"])
            direct=sum_flow.fit_methods(field.read(x[0]),delta[0].reshape(len(full),-1),full)["direct_rbf"]
            halves,k=exchange.resting_aliquots(cells,held,hs)
            obs=np.stack([np.stack([[sum_flow.cdf(scores,cuts) for scores in halves[d,h][1]]
                                    for h in hs],axis=1) for d in held])
            # info x person x split rotation x queried history x 15 CDF values
            inputs=np.stack([np.broadcast_to(field.read(x[0,hs]),obs.shape),obs,obs[::-1]])
            state=field.bins(inputs).reshape(*inputs.shape[:-1],field.AXES,4)
            answers=[field.read(field.advance(state,kernel))-inputs for kernel in (ordered,endpoint,signed)]
            rbf=np.stack([direct.branch(v) for v in inputs.reshape(-1,15)]).reshape(inputs.shape)
            answers.extend([rbf,np.broadcast_to(delta.mean((0,1)).ravel(),inputs.shape)])
            predictions=np.stack(answers)
            plus=np.stack([[sum_flow.cdf(cells[d,h,1][1],cuts) for h in hs] for d in held])
            truth=plus[:,None]-obs[:,::-1]
            group_pairs=np.array(list(combinations(range(len(hs)),2)))
            i,j=group_pairs.T
            fold=dict(scheme=scheme,number=16*train+num, train_donor=str(donors[train]),
                      test_donors=donors[held].tolist(),histories=histories[hs].tolist(),methods=methods,
                      counts_per_input_or_scoring_half=k.tolist())
            exchange.group_scores(truth,predictions,fold,"branch",histories[hs],rows)
            ydiff=truth[:,:,i]-truth[:,:,j]
            pdiff=np.take(predictions,i,axis=4)-np.take(predictions,j,axis=4)
            exchange.group_scores(ydiff,pdiff,fold,"history_by_suffix",
                 [f"{histories[hs[a]]}__{histories[hs[b]]}" for a,b in group_pairs],rows)
            folder=out/"exchange"
            folder.mkdir(exist_ok=True)
            ids={f"rest_indices_{d}_{h}":halves[d,h][0] for d in held for h in hs}
            np.savez_compressed(folder/f'{fold["number"]:02d}.npz',train=train,held=held,query=hs,full=full,
                cuts=cuts,counts=k,methods=methods,info=["open","own","swap"],inputs=inputs,stim=plus,
                score_rest=obs[:,::-1],truth=truth,predictions=predictions,pairs=group_pairs,
                ordered_Q=q,endpoint_Q=qe,signed=signed,**ids)
            folds.append(fold)
    macro,by_donor,paired=exchange.summarize(rows)
    return dict(macro_rmse=macro,by_donor_mse=by_donor,paired=paired,folds=folds,
                scope="Only one donor is used for training; cross-donor fitting is unavailable. Both arms "
                      "are observed at the same clock time. Each own/swap conditioning aliquot "
                      "uses the same number of nuclei, disjoint from the scored resting aliquot.")


def main(args):
    donors,histories,cells=sum_flow.load_panel(args.panel)
    assert (len(donors),len(histories))==(3,6)
    args.out.mkdir(parents=True,exist_ok=True)
    results,audit,nfits=endpoint_and_replay(cells,donors,args.run,args.out)
    update=held_exchange(cells,donors,histories,args.out)
    report=dict(endpoint_and_matched_controls=results,cache_replay_max_abs_error=audit,
                weight_sets_replayed=nfits,observational_exchange=update)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("panel","run","out"):
        p.add_argument("--"+name,type=Path,required=True)
    main(p.parse_args())
