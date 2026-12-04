"""Evaluate predictions in the observable utility space and separate pair mean from assignment."""
from collections import defaultdict
import argparse
import json
from pathlib import Path

import numpy as np

from paired_menu import METHODS, load_panel


def best(p):
    return np.isclose(p, p.max(1, keepdims=True), rtol=0., atol=1.e-10)


def judge(rows, y, p):
    winners = best(p)
    return y.max(1) - (winners*y).sum(1)/winners.sum(1)


def reliable_winner(rep, panel):
    if panel == "PDO":
        lo, hi = np.nanmin(rep, axis=1), np.nanmax(rep, axis=1)
        idx = int(lo.argmax())
        return idx if lo[idx] > np.delete(hi, idx).max() else None
    tops = rep.argmax(0)
    unique = np.isclose(rep, rep.max(0, keepdims=True), atol=1.e-10, rtol=0.).sum(0) == 1
    return int(tops[0]) if np.all(unique) and np.all(tops == tops[0]) else None


def score(folder, data, panel):
    by = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    cases = []
    readout = {}
    coordinates = set()
    same_map_error = 0.
    all_splits = []
    for path in sorted(folder.glob("fold-*.npz")):
        with np.load(path) as v:
            query, donor, train = (v[n] for n in ("query", "donor", "train"))
            ids, stage = data["ids"], data["stage"]
            assert not set(ids[query]) & set(ids[train])
            assert np.array_equal(stage[query], stage[donor])
            assert np.array_equal(query.reshape(-1,2)[:,::-1].ravel(), donor)
            truth = np.nanmean(data["rep"][query], axis=2)
            models = {k:v[k] for k in METHODS}
        same_map_error = max(same_map_error, float(np.max(np.abs(models["same_map"]-models["same_map_direct"]))))
        coordinates.update(query.tolist())
        all_splits.append(path.stem)
        observed_by_pair = truth.reshape(-1,2,truth.shape[-1])
        target_mean = observed_by_pair.mean(1, keepdims=True)
        predicted_pair = models["graph"].reshape(observed_by_pair.shape)
        model_mean = predicted_pair.mean(1, keepdims=True)
        models["oracle_pair_mean"] = (target_mean+predicted_pair-model_mean).reshape(truth.shape)
        models["oracle_pair_difference"] = (model_mean+observed_by_pair-target_mean).reshape(truth.shape)
        models["oracle_pair_average_only"] = np.broadcast_to(target_mean, observed_by_pair.shape).reshape(truth.shape)
        for k, row in enumerate(query[::2]):
            r, s = query[2*k:2*k+2]
            a, b = (reliable_winner(data["rep"][i], panel) for i in (r,s))
            if a is not None and b is not None and a != b:
                sol = {}
                for name, outputs in models.items():
                    z = outputs[2*k:2*k+2]
                    left, right = z[0,a]-z[0,b], z[1,b]-z[1,a]
                    sol[name] = [bool(min(left,right)>1.e-10), bool(best(z)[0,a] and best(z)[1,b]
                                  and np.all(best(z).sum(1)==1)), float(left+right)]
                cases.append(dict(stage=str(stage[row]), identifiers=ids[[r,s]].tolist(), outcomes=sol))
        for name, p in models.items():
            regrets = judge(query, truth, p)
            err = p-truth
            menu_mse = np.mean((err-err.mean(1, keepdims=True))**2, axis=1)
            pairs = err[::2]-err[1::2]
            # Mean square over all unordered action pairs for each held pair of sources.
            double_mse = 2*pairs.shape[1]/(pairs.shape[1]-1)*np.var(pairs,axis=1)
            for ident, regret, sm, dm in zip(ids[query], regrets, menu_mse, double_mse.repeat(2)):
                d = by[name][str(ident)]
                d["regret"].append(regret)
                d["menu_rmse"].append(sm)
                d["did_rmse"].append(dm)
    for name, group in by.items():
        each = {g:{k:float(np.mean(v) if k=="regret" else np.sqrt(np.mean(v))) for k,v in val.items()}
                for g,val in group.items()}
        scores = {k:float(np.mean([v[k] for v in each.values()])) for k in next(iter(each.values()))}
        readout[name] = dict(**scores, sources=each,
                        strict_order=sum(c["outcomes"][name][0] for c in cases),
                        strict_top=sum(c["outcomes"][name][1] for c in cases))
    comparisons = {}
    for baseline in ("common", "direct", "swap", "skip"):
        deltas = []
        for metric in ("regret", "did_rmse"):
            v = np.array([v[metric]-readout[baseline]["sources"][s][metric]
                          for s,v in readout["graph"]["sources"].items()])
            deltas.append(dict(metric=metric, mean=float(v.mean()), wins=int(np.sum(v < -1.e-10)),
                               worst_delete_one=float(((v.sum()-v)/(len(v)-1)).max())))
        comparisons[baseline] = deltas
    ready = all(d["worst_delete_one"] < -1.e-10 for name in ("common","direct","swap") for d in comparisons[name])
    improved = any(c["outcomes"]["graph"][1] and not c["outcomes"]["direct"][1]
                   and not c["outcomes"]["swap"][1] for c in cases)
    return dict(panel=panel, sources=len(np.unique(data["ids"])), matched_menus=len(coordinates), folds=len(all_splits),
                reliable_opposite=len(cases), readouts=readout, graph_minus=comparisons, fold_cases=cases,
                score_tie="mean utility over tied firsts", shared_map_max_error=same_map_error,
                proceed_open_loop=bool(ready and improved))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("scores", type=Path)
    args = parser.parse_args()
    report = {p:score(args.out/p, load_panel(p,Path("PDO-input.npz")),p) for p in ("CHLA9","A673","PDO")}
    args.scores.write_text(json.dumps(report, indent=2, allow_nan=False))
    for p,r in report.items():
        print(p,r["reliable_opposite"],[(m,round(r["readouts"][m]["regret"],5),
                round(r["readouts"][m]["did_rmse"],5),r["readouts"][m]["strict_order"])
                     for m in ("common","direct","graph","swap","oracle_pair_mean","oracle_pair_difference")],
              r["proceed_open_loop"])
