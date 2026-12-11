"""Locked policy evaluated on a dose-integrated outcome and an alternative state modality."""
from pathlib import Path
from types import SimpleNamespace
import json,sys
import numpy as np
import rdata
from data import ewing, RAW
from develop import dump,sha
from evaluate import assess,leave

def ttc():
    raw=rdata.conversion.convert(rdata.parser.parse_file(RAW/'dr_TTC466.rds'))
    days=list(raw.values());people=[];sources=[];middle=[];truth=[];stages=[];coverage=[]
    acts=sorted(set(next(iter(days[0].values())).coords['dim_1'].values)-{'NaThio'})
    def control(mat):
        v=np.nanmean(mat.values[:,mat.coords['dim_1'].values=='NaThio'],axis=1)
        return np.sign(v)*np.log1p(abs(v))
    for g in range(1,6):
        orig=control(days[0]['R'+str(g)])
        for t in 'CFI':
            mat=days[ord(t)-65]['R'+str(g)];cols=mat.coords['dim_1'].values
            vals=np.stack([mat.values[:,cols==a] for a in acts],1).astype(float)
            v=control(mat);ref=np.nanmedian(np.nanmean(vals[-1],axis=1))
            ok=bool(ref>0 and np.isfinite(v).all() and np.isfinite(orig).all() and np.isfinite(vals[3]).any(1).all())
            coverage.append([g,t,ok])
            if ok:
                truth.append(-vals/ref);middle.append(v);sources.append(orig);people.append(str(g));stages.append('A'+t)
    yy=np.stack(truth);ys=np.nanmean(yy[:,3],axis=2)
    return SimpleNamespace(name='TTC',ids=np.array(people),start=np.array(sources),middle=np.array(middle),y=ys,context=np.array(stages),prefix=np.array(stages),
         menus=[[(np.arange(11),v)] for v in ys],all_doses=yy,acts=acts),coverage

def run(h):
    assert sha('lock.json')==h;lock=json.loads(Path('lock.json').read_text())
    p,_=ewing();p.y=np.nanmean(p.all_doses,axis=(1,3));p.menus=[[(np.arange(11),u)] for u in p.y]
    assert np.isfinite(p.y).all()
    t,cov=ttc()
    out=dict(coverage=cov,panels={})
    for key,d in [('Ewing_all7_refit',p),('TTC_control',t)]:
        out['panels'][key]=assess(d,leave(d,2),lock['paths'],key)
    dump('secondary.json',out)
if __name__=='__main__':run(sys.argv[1])

