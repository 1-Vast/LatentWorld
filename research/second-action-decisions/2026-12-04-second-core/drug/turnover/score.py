"""Proper scores, independent arithmetic, and split-level reproducibility."""
from collections import defaultdict
from pathlib import Path
import json
import numpy as np
import pandas as pd


def load_data():
    with np.load('locked/forecasts.npz') as raw:
        index, p, inp = raw['index'], raw['prob'], raw['input_count']
    with np.load('locked/labels.npz') as raw:
        n, y = raw['counts'].T
    assert np.array_equal(n, inp)
    grid = np.arange(p.shape[1])
    cdf = p.cumsum(1)
    crps = ((cdf - (grid >= y[:, None])) ** 2).sum(1)
    frame = pd.DataFrame(index, columns='study batch fold drug family start end route model'.split())
    frame['n'], frame['y'], frame['extinct'] = n, y, y == 0
    frame['risk'] = p[:, 0]
    frame['brier'] = (p[:, 0] - (y == 0)) ** 2
    frame['mean'] = p @ grid
    frame['mse'] = (frame['mean'] - y) ** 2
    frame['crps'] = crps
    frame['tail'] = p[:, -1]
    v = {}
    matrix = np.abs(grid[:,None] - grid)
    check = np.linspace(0,len(p)-1,501,dtype=int)
    independent = (p[check] * abs(grid-y[check,None])).sum(1) - .5*np.einsum('ij,jk,ik->i', p[check], matrix, p[check])
    v['independent_CRPS_maxabs'] = float(np.max(abs(independent-crps[check])))
    v['max_pmf_rowsum_error'] = float(abs(p.sum(1)-1).max())
    v['minimum_probability'] = float(p.min())
    v['matched_single_marginal_direct'] = {}
    for prefix in ['moment','observed']:
        a = frame[frame.model.eq(prefix+'-dependent') & frame.route.eq('direct') & frame.n.eq(1)]
        b = frame[frame.model.eq({'moment':'moment-common','observed':'observed-independent'}[prefix]) & frame.route.eq('direct') & frame.n.eq(1)]
        v['matched_single_marginal_direct'][prefix]=float(abs(p[a.index]-p[b.index]).max())
    for mode in ['replay','poison']:
        with np.load(mode+'/forecasts.npz') as redo:
            v[mode]={'rows':len(p),'same_index':bool(np.array_equal(index,redo['index'])),'maxabs_probability':float(np.max(abs(p-redo['prob'])))}
    with np.load('locked/weights.npz') as orig,np.load('replay/weights.npz') as repeat:
        v['weights_count']=len(orig.files)
        v['all_weights_identical']=all(np.array_equal(orig[k],repeat[k]) for k in orig.files)
        # Recompose one matrix row for each twostep state on a systematic grid.
        checks = frame[frame.route.eq('two-step')].iloc[::157]
        errs=[]
        for i,r in checks.iterrows():
            s=int(r.start)//12
            base=f'{r.study}/{r.fold}/{r.drug}/'
            a=orig[f'{base}{s}-{s+1}/{r.model}']
            b=orig[f'{base}{s+1}-{s+2}/{r.model}']
            errs.append(np.max(abs(a[r.n]@b-p[i])))
        v['recomposed_rows']=len(errs)
        v['recomposed_maxabs']=float(max(errs))
    return frame,v


def metrics(df):
    by = df.groupby(['route','model','batch','fold','drug','start'])[['brier','crps','mse','risk','extinct','tail']].mean()
    avg=by.groupby(['route','model']).mean()
    avg['count_rmse']=np.sqrt(avg.pop('mse'))
    return {route:part.droplevel('route').T.to_dict() for route,part in avg.groupby(level='route')}


def summarize(df):
    reference=df[df.model.eq('poisson') & df.route.eq('direct')]
    return {'queries':len(reference),'families':reference.family.nunique(),'extinctions':int(reference.extinct.sum()),'scores':metrics(df)}


if __name__ == '__main__':
    data,checks=load_data()
    result={}
    for study,df in data.groupby('study'):
        print(study,sorted(df.drug.unique()))
        active = df[~df.drug.str.endswith('-control')]
        result[study]={'all':summarize(df),'multi':summarize(df[df.n.ge(2)]),'active':summarize(active),'active_multi':summarize(active[active.n.ge(2)]),'by_batch':{str(k):summarize(x[x.n.ge(2)]) for k,x in active.groupby('batch')},'by_drug':{str(k):summarize(x[x.n.ge(2)]) for k,x in df.groupby('drug')}}
    Path('summary.json').write_text(json.dumps(result))
    Path('verification.json').write_text(json.dumps(checks,indent=2))
