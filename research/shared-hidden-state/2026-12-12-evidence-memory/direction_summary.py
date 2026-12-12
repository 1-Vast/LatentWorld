"""Paired summaries, one weight per origin, loss averaged over seeds first."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from sources import write


META='row component linked largest fold tier method mid end'.split()
BASE='mse12 mseend other12 otherend ce brier cos12 cosend cos2 res12 resend res2 future12 futureend length12 lengthend length2'.split()
MAIN='mse12 mseend ce cosend cos2 futureend'.split()
PAIRS={
    'Ta':'T D Da R S Tswap Ta_clear Ta_near Ta_external Ta_random Ta_mean Ta_null mean rbf ridge Fa Trev Tstop',
    'T':'D R S mean rbf ridge T_near T_external T_clear T_mean',
    'Da':'D Dswap Drev mean rbf',
    'D':'D0 mean rbf',
    'rbf':'mean',
}
META_SEED=META+['seed']


def read(name,k):
    return pd.DataFrame(dict(np.load(Path('studies/direction')/name/(k+'.npz'))))


def save(rows,name,stem):
    pd.DataFrame(rows).to_csv('evidence/'+name+'_'+stem+'.csv',index=False,float_format='%.12g')


def aggregate(df):
    assert not df.duplicated(META_SEED).any()
    values=[k for k in df if k not in META_SEED]
    return df.groupby(META,as_index=False)[values].mean()


def summarize(name,df,keys):
    rows=[]
    for (tier,m),s in df.groupby(['tier','method']):
        for g in ['all']+sorted(s.fold.unique().tolist()):
            a=s if g=='all' else s[s.fold==g]
            means=a[keys].mean().to_dict()
            for key in ('length12','lengthend','length2'):
                if key in means:
                    means[key]=np.sqrt(means[key])
            rows.append(dict(tier=tier,method=m,fold=g,n=len(a),mid=(a.mid>0).sum(),end=(a.end>0).sum(),
                             pair=(a.end>=2).sum(),triple=((a.mid>0)&(a.end>0)).sum(),**means))
    return rows


def comparisons(name,d,raw):
    rows=[]
    cache={}
    def paired(tab,a,b,metric,label='blind'):
        u=tab[tab.method==a].set_index('row')
        v=tab[tab.method==b].set_index('row')
        dif=(u[metric]-v[metric]).dropna().sort_index()
        if b=='D0' and metric in ('mse12','cos2'):
            assert not len(dif)
            return
        assert len(dif),(a,b,metric)
        keys=u.loc[dif.index,'component'].to_numpy()
        clusters,inv=np.unique(keys,return_inverse=True)
        interval=[np.nan]*2
        if name=='biddy':
            key=tuple(dif.index)
            if key not in cache:
                n=len(clusters)
                rng=np.random.default_rng(774)
                w=rng.multinomial(n,np.ones(n)/n,size=10000)
                cache[key]=w/(w@np.bincount(inv))[:,None]
            totals=np.bincount(inv,weights=dif.values)
            interval=np.quantile(cache[key]@totals,[.025,.975])
        lower=metric.startswith('mse') or metric in ('ce','atac_ce')
        wins=np.nan
        if label=='blind':
            z=raw[(raw.method.isin([a,b]))&(raw.tier=='blind')]
            res=z.groupby(['method','seed'])[metric].mean()
            va,vb=res.loc[a],res.loc[b]
            if len(va)>1 or len(vb)>1:
                e=va.to_numpy()-vb.to_numpy()
                wins=int((e<0 if lower else e>0).sum())
        vals=dict(test=label,a=a,b=b,metric=metric,n=len(dif),groups=len(clusters),a_minus_b=dif.mean(),
                  lower95=interval[0],upper95=interval[1],seeds_favor_a=wins)
        for key in ('largest','linked'):
            omit=u.loc[dif.index,key].to_numpy(dtype=bool)
            vals['drop_'+key]=dif[~omit].mean()
        for j,s in dif.groupby(u.loc[dif.index,'fold']):
            vals['fold'+str(j)]=s.mean()
        rows.append(vals)

    blind=d[d.tier=='blind']
    for a,bs in PAIRS.items():
        for b in bs.split():
            for metric in MAIN+(['atac_ce'] if name=='iep' else []):
                paired(blind,a,b,metric)
    seen=d[d.tier=='seen'].copy()
    seen['method']='seen_'+seen['method']
    both=pd.concat([seen,blind])
    for m in ('Ta','T','D','Da','mean','rbf','ridge'):
        for metric in ('mseend','ce'):
            paired(both,'seen_'+m,m,metric,'restart')
    return rows


def main(name):
    raw=read(name,'loss')
    d=aggregate(raw)
    keys=[k for k in d if k not in META]
    save(summarize(name,d,keys),name,'direction')
    save(summarize(name,d[d.mid>0],BASE),name,'restart')
    save(summarize(name,d[d.end>=2],BASE),name,'pair_cohort')
    save(comparisons(name,d,raw),name,'contrasts')
    save(raw[(raw.tier=='blind')&raw.method.isin(PAIRS)].groupby(
        ['method','seed'],as_index=False)[BASE].mean(),name,'seeds')
    geo=aggregate(read(name,'local'))
    cols=[k for k in geo if k not in META]
    save(summarize(name,geo,cols),name,'geometry')
    support=d[(d.tier=='blind')&(d.method=='Ta')]
    counts={}
    for key,mask in dict(all=support.mid>=0,early=support.mid>0,terminal=support.end>0,
                          pair=support.end>=2,triple=(support.mid>0)&(support.end>0),
                          triple_pair=(support.mid>0)&(support.end>=2)).items():
        a=support[mask]
        counts[key]=dict(n=len(a),components=a.component.nunique(),linked=int(a.linked.sum()),
                         recovered=int(a.end.sum()))
    write('evidence/'+name+'_support.json',counts)


if __name__=='__main__':
    main(sys.argv[1])
