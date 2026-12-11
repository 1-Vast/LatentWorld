"""Controlled study of latent prediction, hidden history and hindsight-only information."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def sample(random, size, nuisance_scale):
    signal, memory, unavailable, nuisance = random.normal(size=(4, size))
    context = memory + random.normal(scale=.18, size=size)
    noise = random.normal(scale=.12, size=(size,3))
    def endpoints(past):
        return np.column_stack((.8*signal, .15*signal+.75*past, .10*signal-.55*past)) + noise
    return signal, memory, context, nuisance_scale*nuisance, endpoints(memory), endpoints(unavailable)


def design(data, permutation=None):
    signal, memory, context, nuisance, _, _ = data
    return {'current_pca1': nuisance[:, None], 'current_full': np.column_stack((signal,nuisance)),
            'predictive_signal1': signal[:, None], 'history': np.column_stack((signal,context)),
            'history_scrambled': np.column_stack((signal,context if permutation is None else context[permutation])),
            'hidden_oracle': np.column_stack((signal,memory))}


def fit(source, target):
    means = source.mean(0)
    centers = target.mean(0)
    x = source - means
    coef = np.linalg.solve(x.T@x+.01*np.eye(x.shape[1]),x.T@(target-centers))
    return means, centers, coef


def main(out):
    rows=[]
    for seed in (7,17,29):
        rng=np.random.default_rng(seed)
        training=sample(rng,512,8)
        holdout=sample(rng,128,13)
        a,b=design(training),design(holdout,rng.permutation(128))
        assert np.var(training[3])>np.var(training[0])
        for condition in ('persistent_memory','unobserved_memory'):
            index=4 if condition=='persistent_memory' else 5
            for arm in a:
                if arm=='hidden_oracle' and condition=='unobserved_memory':
                    continue
                center,bias,coef=fit(a[arm],training[index])
                prediction=(b[arm]-center)@coef+bias
                square=(holdout[index]-prediction)**2
                rows.extend(dict(seed=seed,unit=i,condition=condition,arm=arm,horizon=h+1,square=float(v))
                            for i,values in enumerate(square) for h,v in enumerate(values))
    summary={}
    for condition in sorted({r['condition'] for r in rows}):
        summary[condition]={}
        for arm in sorted({r['arm'] for r in rows if r['condition']==condition}):
            summary[condition][arm]=[float(np.sqrt(np.mean([r['square'] for r in rows if
                r['condition']==condition and r['arm']==arm and r['horizon']==h]))) for h in (1,2,3)]
    assert summary['persistent_memory']['history'][1]<.30
    assert summary['persistent_memory']['current_full'][1]>.60
    assert summary['unobserved_memory']['history'][1]>.60
    # Equally likely hidden environments have the same current observation and one-step endpoint.
    first=np.array([0,0,0,0]); second=np.array([-1,1,-1,1])
    exactly=[float(np.mean((value-value.mean())**2)) for value in (first,second)]
    assert exactly==[0.,1.]
    out.mkdir(parents=True,exist_ok=False)
    with (out/'unit_scores.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=rows[0]); writer.writeheader();writer.writerows(rows)
    (out/'result.json').write_text(json.dumps(dict(rmse=summary,exact_conditional_mse=exactly),indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    main(parser.parse_args().out)
