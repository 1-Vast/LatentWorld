"""Evaluate every candidate under one model with both candidate drugs held out.

Ranking diagnostics for E2/E3. All four doses of both evaluated compounds are
absent from each fit. Each pair receives equal weight within each target plate.
"""
import itertools
import json

import numpy as np

from frozen import HERE, folds, rank8, reduced, rms
from transfer import ridge


def concordance(a,b):
    if abs(a)<=1e-10 or abs(b)<=1e-10:
        return .5
    return float(np.sign(a)==np.sign(b))


def run():
    rows = []
    for source,target,x,y,truth,plates,drugs,doses,cov in folds():
        p = rank8(cov)
        totals = {}
        for left,right in itertools.combinations(sorted(set(drugs)),2):
            query = (drugs==left)|(drugs==right)
            # Two candidates must have received the same nominal dose on the same target plate.
            pairs = []
            idx = np.flatnonzero(query)
            for i,j in itertools.combinations(range(len(idx)),2):
                a,b = idx[i],idx[j]
                if drugs[a]!=drugs[b] and doses[a]==doses[b] and plates[a]==plates[b]:
                    pairs.append((i,j,a,b))
            if not pairs:
                continue
            t = ~query
            lam = np.sum(x[t]**2)/x.shape[1]
            yp = ridge(x[t]@p,y[t],x[query]@p,lam)
            yd = reduced(x[t],y[t],x[query])
            scores = {"static_in":rms(yp),"dynamic_rrr":rms(yd),"same_dose":np.zeros(len(idx)),
                      "raw_early_rms":rms(x[query])}
            actual = rms(truth[query])
            for i,j,a,b in pairs:
                for name,est in scores.items():
                    key = (plates[a],name)
                    if key not in totals:
                        totals[key]=[0.,0]
                    totals[key][0] += concordance(est[i]-est[j],actual[i]-actual[j])
                    totals[key][1] += 1
        for (plate,name),(hit,n) in sorted(totals.items()):
            assert n==2162
            rows.append(dict(source=source,target=target,plate=plate,arm=name,pairs=n,concordance=hit/n))
    macro = {a:float(np.mean([r["concordance"] for r in rows if r["arm"]==a])) for a in sorted({r["arm"] for r in rows})}
    result = dict(macro=macro,plates=rows)
    (HERE/"candidate-audit.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(macro)


if __name__=="__main__":
    run()
