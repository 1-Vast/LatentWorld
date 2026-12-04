"""Independent grouped scoring, held-replicate localization, graph geometry and leakage checks."""
from collections import defaultdict
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from paired_menu import GRAPH, METHODS, feature_axes, fold, load_panel, make_kernel, metadata, tune


def choice_loss(y, p):
    top = np.isclose(p, p.max(1, keepdims=True), rtol=0., atol=1.e-10)
    return y.max(1)-(y*top).sum(1)/top.sum(1)


def split_reads(rep, panel, rotation):
    if panel != "PDO":
        return np.mean(np.delete(rep, rotation, axis=2), axis=2), rep[:,:,rotation]
    # Replicate dots are independent per drug, with unequal counts and no shared well IDs.
    rng = np.random.default_rng(920+rotation)
    before, after = np.empty(rep.shape[:2]), np.empty(rep.shape[:2])
    for i,j in np.ndindex(before.shape):
        v = rep[i,j,np.isfinite(rep[i,j])]
        order = rng.permutation(len(v))
        before[i,j], after[i,j] = np.mean(v[order[1:]]), v[order[0]]
    return before, after


def check(name, folder, report, replay):
    data = load_panel(name, Path("PDO-input.npz"))
    ids, stage, rep = data["ids"], data["stage"], data["rep"]
    truth = np.nanmean(rep, axis=2)
    many = sorted(folder.glob("fold-*.npz"))
    raw = defaultdict(lambda:defaultdict(list))
    reads = defaultdict(lambda:defaultdict(list))
    corrected = []
    prospective_pairs = []
    cycles = []
    recovered = []
    exact = []
    audited, score_checks = 0, 0
    poison = []
    relabel_max = 0.
    source_split = [(a,b) for a,b in itertools.combinations(np.unique(ids),2)]
    for path in many:
        f = int(path.stem.split("-")[1])
        held = source_split[f]
        pred = dict(np.load(path))
        fit = dict(np.load(folder/("fit-%02d.npz"%f)))
        q, tr = pred["query"],pred["train"]
        assert set(ids[q]) == set(held) and set(ids[tr]).isdisjoint(held)
        n = rep.shape[1]
        a,b = np.triu_indices(n,1)
        y = truth[q]
        for method in METHODS:
            p = pred[method]
            reg = choice_loss(y,p)
            error = p-y
            err = (error[::2]-error[1::2])
            mse = np.mean((err[:,a]-err[:,b])**2,axis=1)
            for i, rg, ms in zip(q, reg, np.repeat(mse, 2)):
                raw[method][(str(ids[i]),str(stage[i]))].append((rg,ms))
        query_pair = q.reshape(-1,2)
        pair_pred = pred["graph"].reshape(-1,2,n)
        mean_p = pair_pred.mean(1, keepdims=True)
        for rotation in range(3 if name != "PDO" else 12):
            evidence, future = split_reads(rep,name,rotation)
            measured = evidence[query_pair]
            mean_y = measured.mean(1,keepdims=True)
            choices = dict(unchanged=pair_pred, fix_pair_mean=mean_y+pair_pred-mean_p,
                           fix_pair_difference=mean_p+measured-mean_y, full_measured=measured)
            for arm,p in choices.items():
                regrets=choice_loss(future[q],p.reshape(y.shape))
                for i,v in zip(q,regrets):
                    reads[arm][(str(ids[i]),str(stage[i]))].append(v)
            # Identify reliable opposite top using evidence reads only, then test held-read ranks.
            if name != "PDO":
                before = np.delete(rep, rotation, axis=2)
                for h,(i,j) in enumerate(query_pair):
                    order = before[[i,j]].argmax(1)
                    if np.any(order[:,0] != order[:,1]) or order[0,0] == order[1,0]:
                        continue
                    z = before[[i,j]]
                    if np.any(np.isclose(z,z.max(1,keepdims=True),rtol=0,atol=1e-10).sum(1) != 1):
                        continue
                    aa,bb = order[:,0]
                    true_signs = np.sign([future[i,aa]-future[i,bb], future[j,aa]-future[j,bb]])
                    correct = {}
                    for arm,t in choices.items():
                        pred_signs = np.sign([t[h,0,aa]-t[h,0,bb],t[h,1,aa]-t[h,1,bb]])
                        correct[arm] = bool(np.all(true_signs!=0) and np.array_equal(pred_signs,true_signs))
                    repeats_opposite = bool(true_signs[0] == 1 and true_signs[1] == -1)
                    prospective_pairs.append(dict(phase=str(stage[i]), rows=[int(i),int(j)],
                            drugs=[int(aa),int(bb)], repeat=rotation, still_opposite=repeats_opposite, correct=correct))
                    if not repeats_opposite:
                        continue
                    corrected.append({arm: bool(t[h,0,aa]>t[h,0,bb]+1.e-10 and t[h,1,bb]>t[h,1,aa]+1.e-10)
                                      for arm,t in choices.items()})
        # Reconstruct raw edge estimates from fitted state axes, independently solve weighted least squares.
        ts,qs,ref = metadata(data,tr,q)
        vals,_,project = feature_axes(make_kernel(data,tr,q,q,"measured",ts,qs,ref),False)
        rank,alpha = GRAPH[fit["selected"][0]]
        beta = fit["linear_beta"]
        edge = (project/(vals+alpha)) @ ((beta[:,a]-beta[:,b])*(fit["edge_axis_rank"]<rank))
        inc = np.eye(n)[a]-np.eye(n)[b]
        weight = fit["weight"]
        z = np.linalg.lstsq(inc*np.sqrt(weight[:,None]), edge.T*np.sqrt(weight[:,None]),rcond=None)[0].T
        common = fit["mean_utility"][qs]
        recovered.append(float(np.abs(z+common-pred["graph"]).max()))
        tar = (y-common) @ inc.T
        def norm(v):
            return np.average(v*v,axis=1,weights=weight)
        cut = z @ inc.T
        old,new,lost = norm(edge-tar),norm(cut-tar),norm(edge-cut)
        exact.append(float(np.max(np.abs(old-new-lost))))
        cycles.extend(zip(q,lost,old))
        if f == int(many[0].stem.split("-")[1]):
            scrambled = dict(data, rep=rep.copy())
            where = np.isin(ids,held)
            scrambled["rep"][where] = np.random.default_rng(651).normal(size=rep[where].shape)*1.e5
            opts, _ = tune(scrambled,tr)
            check_p,_ = fold(scrambled,tr,q,q)
            poison.append(float(np.max(np.abs(check_p[opts[0]]-pred["graph"]))))
        if replay is not None:
            for pref in ("fold", "fit"):
                nm = "%s-%02d.npz"%(pref,f)
                with np.load(folder/nm) as left, np.load(replay/nm) as right:
                    assert left.files == right.files
                    for key in left.files:
                        relabel_max = max(relabel_max,float(np.max(np.abs(left[key]-right[key]),initial=0.)))
                        audited+=1
    def agg(raw, balanced):
        result = {}
        for method, records in raw.items():
            group = defaultdict(list)
            for (ident,phase),values in records.items():
                if balanced:
                    group[ident].append(np.mean(values,axis=0))
                else:
                    group[ident].extend(values)
            vals=[np.mean(v,axis=0) for v in group.values()]
            if np.ndim(vals)==1:
                result[method]=float(np.mean(vals))
            else:
                x=np.asarray(vals)
                result[method]=dict(regret=float(x[:,0].mean()),did_rmse=float(np.sqrt(x[:,1]).mean()))
        return result
    regular = agg(raw,False)
    diffs = []
    for k in regular:
        for m,v in regular[k].items():
            diffs.append(abs(v-report["readouts"][k][m]))
            score_checks+=1
    correction={k:sum(x[k] for x in corrected) for k in corrected[0]} if corrected else {}
    prospect={k:sum(x["correct"][k] for x in prospective_pairs) for k in prospective_pairs[0]["correct"]} if prospective_pairs else {}
    return dict(replayed_arrays=audited, replay_max_abs=relabel_max, score_checks=score_checks,
                score_max_abs=max(diffs), poisoned_held_labels_max_abs=max(poison),
                graph_reconstruction_max_abs=max(recovered), graph_error_identity_max_abs=max(exact),
                removed_cyclic_fraction_of_squared_edge_error=sum(x[1] for x in cycles)/sum(x[2] for x in cycles),
                balanced_source_stage=agg(raw,True), rotated_read_regret_source_stage=agg(reads,True),
                selected_using_two_reads=len(prospective_pairs), distinct_selected_pairs=len({(tuple(k["rows"]),tuple(k["drugs"])) for k in prospective_pairs}),
                both_rankings_correct_on_third_read=prospect,
                repeat_validated_opposite_instances=len(corrected), repeat_validated_correct=correction)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("--replay",type=Path)
    args=parser.parse_args()
    primary=json.loads(Path("summary.json").read_text())
    result={p:check(p,args.folder/p,v,None if args.replay is None else args.replay/p) for p,v in primary.items()}
    Path("audit.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    for k,v in result.items():
        print(k,v["score_max_abs"],v["replay_max_abs"],v["removed_cyclic_fraction_of_squared_edge_error"],
              v["rotated_read_regret_source_stage"],v["repeat_validated_opposite_instances"],v["repeat_validated_correct"])
