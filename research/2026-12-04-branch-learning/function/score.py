"""Score archived calls without refitting. Each lineage has one vote."""
import argparse
import json
from pathlib import Path

import numpy as np

from fit import centered


def menu_average(loss, origins, stages):
    out = {}
    for g in np.unique(origins):
        keep = (origins == g)
        out[str(g)] = float(np.mean([loss[keep & (stages == t)].mean() for t in np.unique(stages[keep])]))
    return out


def choices(p):
    hits = np.isclose(p, p.max(axis=1, keepdims=True), atol=1.e-10, rtol=0.)
    return hits / hits.sum(axis=1, keepdims=True)


def assess(p, y, rep, origins, stages, rows, partner):
    pred, actual = centered(p), centered(y)
    k = y.shape[1]
    err = pred - actual
    # Averaging over all unordered drug pairs after centering across the menu.
    branch = (2*k/(k-1)) * (err**2).mean(1)
    interaction = (2*k/(k-1)) * ((err[::2] - err[1::2])**2).mean(1)
    cost = y.max(1) - (choices(p)*y).sum(1)
    measures = {'contrast_rmse':branch, 'interaction_rmse':np.repeat(interaction,2), 'regret':cost}
    metrics, by_origin = {}, {}
    for name, x in measures.items():
        per = menu_average(x, origins, stages)
        by_origin[name] = per
        avg = float(np.mean(list(per.values())))
        metrics[name] = float(np.sqrt(avg)) if name.endswith('rmse') else avg
    # Distinct withheld pairs on which all complete technical replicates agree.
    ballots=np.argmax(np.where(np.isfinite(rep),rep,-np.inf),axis=1)
    reliable=np.isfinite(rep).all(axis=(1,2)) & (ballots==ballots[:,[0]]).all(1)
    wins=ballots[:,0]
    for i in range(len(y)):
        if reliable[i]:
            reliable[i]=bool((np.isclose(rep[i],rep[i].max(axis=0,keepdims=True),atol=1e-10,rtol=0).sum(axis=0)==1).all())
    pairs=(reliable[::2] & reliable[1::2] & (wins[::2]!=wins[1::2]))
    votes=choices(p)
    correct=np.isclose(votes[np.arange(len(y)),wins],1)
    metrics.update(distinct_stable_pairs=int(pairs.sum()), both_hits=int((pairs & correct[::2] & correct[1::2]).sum()))
    assert np.array_equal(rows[::2],partner[1::2]) and np.array_equal(rows[1::2],partner[::2])
    example = err[:2, :, None] - err[:2,None,:]
    tri = np.triu_indices(k,1)
    assert np.isclose(np.mean((example[0]-example[1])[tri]**2),interaction[0])
    return metrics, by_origin


def comparison(data, methods):
    pred = data['branch_open']
    pe = centered(pred - data['truth'])
    err2 = ((pe[::2]-pe[1::2])**2).mean(1)
    ids, stage = data['ids'], data['stage']
    k = data['truth'].shape[1]
    result = {}
    for rival in methods:
        rr = centered(data[rival] - data['truth'])
        rr2 = ((rr[::2]-rr[1::2])**2).mean(1)
        deltas=[]
        for exclude in np.unique(ids):
            keep=(ids[::2]!=exclude) & (ids[1::2]!=exclude)
            ix=np.repeat(keep,2)
            def agg(x):
                v=menu_average(np.repeat(x[keep],2),ids[ix],stage[ix])
                return float(np.sqrt(2*k/(k-1)*np.mean(list(v.values()))))
            deltas.append(agg(err2)-agg(rr2))
        result[rival]={'leave_one_lineage_pairs_out_gap':[min(deltas),max(deltas)],
                       'changed_first_choice_rows':int(np.any(choices(pred)!=choices(data[rival]),axis=1).sum())}
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path); args=p.parse_args()
    output={}
    for name in ('CHLA9','A673'):
        with np.load(args.folder/f'{name}.npz',allow_pickle=False) as d:
            methods=[k for k in d.files if k not in {'truth','rep','row','partner','ids','stage','fold','actions'}]
            scores={}; per={}
            for m in methods:
                scores[m],per[m]=assess(d[m],d['truth'],d['rep'],d['ids'],d['stage'],d['row'],d['partner'])
            ranges=comparison(d,('state_open','direct','direct_full','branch_swap','common'))
            output[name]=dict(scores=scores,per_lineage=per,reference_checks=ranges)
    (args.folder/'scores.json').write_text(json.dumps(output,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()

