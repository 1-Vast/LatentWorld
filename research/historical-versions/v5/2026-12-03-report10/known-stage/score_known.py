"""Recompute culture-equal cross-plate losses and matched-donor swap comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np


def components(donor_sets):
    parts = []
    for culture, donors in donor_sets.items():
        old = [part for part in parts if any(donors & donor_sets[c] for c in part)]
        parts = [part for part in parts if part not in old] + [{culture}.union(*old)]
    return [sorted(p) for p in parts]


def interval(rows, groups, metric):
    values = {r["culture"]: r[metric] for r in rows if r[metric] is not None}
    stats = [(sum(values[c] for c in g if c in values), sum(c in values for c in g)) for g in groups]
    pairs = np.asarray([pair for pair in stats if pair[1]])
    draws = pairs[np.random.default_rng(20261203).integers(len(pairs), size=(10000,len(pairs)))].sum(axis=1)
    return dict(mean=float(np.mean(list(values.values()))),
                interval95=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist(),
                positive_cultures=sum(v>1e-14 for v in values.values()), n_cultures=len(values))


def report(out):
    development = json.loads((out/"development.json").read_text(encoding="utf-8"))
    methods = ["ridge", "mlp", *["mlp_seed_"+str(s) for s in development["seed_list"]]]
    rows = []
    donor_sets = {}
    with np.load(out/"predictions.npz",allow_pickle=False) as saved:
        for fold in development["folds"]:
            pref = fold["key"]+"__"
            group = fold["test"]
            x, middle, layout, donors = [saved[pref+k] for k in ("x", "middle","layout","donors")]
            # Rebuild target without the precomputed change stored by the trainer.
            y = np.stack((middle.mean(1)-x[:,1], middle.mean(1)-x[:,0]),axis=1)
            np.testing.assert_array_equal(y,saved[pref+"target"])
            yref=saved[pref+"reference"]
            blocks = {}
            for i, ids in enumerate(layout):
                blocks.setdefault(tuple(ids), []).append(i)
            for method in methods:
                pred = saved[pref+method]
                mse = float(np.mean((pred-y)**2))
                reference = float(np.mean((yref-y)**2))
                matched_gain = []
                for idx in blocks.values():
                    if len(idx)<2:
                        continue
                    error = np.square(pred[idx,None]-y[None,idx]).mean(axis=(2,3))
                    diag = error.diagonal()
                    matched_gain.extend(((error.sum(0)-diag)/(len(idx)-1) - diag).tolist())
                rows.append(dict(culture=group,start_h=fold["start_h"],method=method,n=len(y),
                                 mse=mse,reference=reference,gain=reference-mse,n_matched=len(matched_gain),
                                 swap_gain=float(np.mean(matched_gain)) if matched_gain else None))
            donor_sets.setdefault(group,set()).update(donors)
    groups = components(donor_sets)
    summary={}
    for t in (0,24):
        summary[t]={}
        for method in methods:
            selected=[r for r in rows if r["start_h"]==t and r["method"]==method]
            summary[t][method]=dict(n=sum(r["n"] for r in selected),
                                    n_matched=sum(r["n_matched"] for r in selected),
                                    **{k:interval(selected,groups,k) for k in ("mse","reference","gain","swap_gain")})
    results=dict(culture_components=groups,summary=summary,rows=rows)
    (out/"scores.json").write_text(json.dumps(results,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({t:{method:{k:result[k]["mean"] for k in ("mse","gain","swap_gain")}
                         for method,result in data.items() if method in ("ridge","mlp")}
                      for t,data in summary.items()}))


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("directory",type=Path)
    report(parser.parse_args().directory)
