"""Frozen chronology and whole-system transfer on organoid fluorescence viability."""
from itertools import combinations
import pandas as pd
from core import *

def arrays(df,domain,c,training=None):
    total={'fac':24,'pdo':48}[domain]
    a,b=df.t0.to_numpy()/total, df.t1.to_numpy()/total
    cols=[np.zeros(len(df))]
    if c['time']:cols += [a,b]
    if c['curve']:cols += [a*a,b*b,a*b]
    if c['balance']:cols += [abs(a-b),np.maximum(0,a-.5),np.maximum(0,b-.5)]
    if c['order']:
        for letter in 'abcdef':
            flag=(df.seq.to_numpy()==letter).astype(float)
            if training is not None:
                flag=np.full(len(df),float((training.seq==letter).mean()))
            cols.append(flag)
            if c['interaction']:
                cols.extend([flag*a,flag*b])
    return np.stack(cols,axis=1)

def model(tr, domain, c):
    return (fit(arrays(tr,domain,c),tr.cv.to_numpy()[:,None],c['ridge']),domain,c,tr.seq.tolist())

def output(w,rows,domain):
    reg,trained,c,seq=w
    other=pd.DataFrame(dict(seq=seq)) if trained!=domain else None
    return pred(reg,arrays(rows,domain,c,other)).ravel()

def metric(y,p):
    i,j=np.triu_indices(len(y),1)
    d=y[i]-y[j];v=p[i]-p[j]
    take=np.isclose(p,p.min(),rtol=0,atol=1e-7)
    valid=abs(d)>1e-7
    win=np.where(abs(v)<=1e-7,.5,(d*v)>0)
    return dict(n=len(y),rmse=float(np.sqrt(np.mean((y-p)**2))),contrast=float(np.sqrt(np.mean((v-d)**2))),
                pairacc=float(win[valid].mean()),regret=float(y[take].mean()-y.min()),random_regret=float(y.mean()-y.min()))

def main():
    tables={k:pd.read_csv(ROOT/'inputs'/(k+'.csv')) for k in ('fac','pdo')}
    configs=dict(time=False,order=False,curve=False,balance=False,interaction=False,ridge=4.)
    changes=[('time',True),('order',True),('ridge',1.),('curve',True),('interaction',True),('balance',True),
             ('ridge',.2),('ridge',2.),('ridge',.6),('ridge',12.)]
    report={};final=[]
    for source,trials in tables.items():
        train=trials[trials.gen==0];devtab=trials[trials.gen==1]
        def dev(c):
            w=model(train,source,c)
            p=output(w,devtab,source)
            return w,p,metric(devtab.cv.to_numpy(),p)['contrast']
        cfg,trace=choose('C-'+source,configs,changes,dev)
        train=trials[trials.gen<=1]
        versions={'selected':cfg,'mean':configs,'order':dict(configs,order=True),'direct':dict(configs,time=True,order=True,ridge=1.)}
        models={k:model(train,source,c) for k,c in versions.items()}
        save_model('C-'+source+'-final',models)
        results={}
        for target,frame in tables.items():
            test=frame[frame.gen>=2].copy()
            if source==target:
                assert not (set(map(tuple,train[['seq','t0','t1']].values)) & set(map(tuple,test[['seq','t0','t1']].values)))
            test['train_system']=source
            test['system']=target
            for name,w in models.items():test[name]=output(w,test,target)
            final.append(test)
            for gen,g in test.groupby('gen'):
                results[target+str(gen)]={k:metric(g.cv.to_numpy(),g[k].to_numpy()) for k in models}
        report[source]=dict(trace=trace,selected=cfg,result=results)
    allrows=pd.concat(final,ignore_index=True)
    allrows.to_csv(ROOT/'predictions/C.csv',index=False)
    # Restrict the primary matched-prefix test to the documented a/b order pair in the three-drug panel.
    # a and b start with the same drug; c--f are excluded unless sequence identities are separately verified.
    for domain in tables:
        x=allrows[(allrows.train_system==domain)&(allrows.system=='fac')&allrows.seq.isin(['a','b'])]
        cases=[]
        for (gen,time),g in x.groupby(['gen','t0']):
            for i,j in combinations(g.index,2):
                u,v=g.loc[i],g.loc[j]
                if u.seq==v.seq:continue
                cases.append(dict(generation=int(gen),first_units=int(time),second_units=[int(u.t1),int(v.t1)],
                                  truth=float(u.cv-v.cv),prediction={k:float(u[k]-v[k]) for k in ('selected','mean','order','direct')}))
        report[domain]['prefix']=cases
    dump('C',report)

if __name__=='__main__':main()
