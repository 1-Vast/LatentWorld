"""Frozen two-stage transfer to a separately published, measured switch-vs-withdrawal comparison."""
from study import *
import study
panel=np.load('/root/autodl-tmp/lcw_time_core_ba8d2e46/project/research/2026-12-02-staged-world/drug/panel.npz')
observed=np.log1p(np.expm1(panel['geo'].astype(float))/100)
group=np.repeat(np.arange(2),2);change=np.tile(np.arange(2),2)
origin=observed[group,0]
idx0=np.arange(len(x),len(x)+4);idx1=idx0+4
tr=np.array(json.loads(Path('fixed/lock.json').read_text())['train'])
cal=Calibrator(tr,basefit(tr))
par=np.load('fixed/weights.npz');assert np.allclose(par['base'],cal.core[1]);conf=json.loads(str(par['config']))
level0=np.tile(panel['geo_fp'][0],(4,1));level1=change[:,None]*panel['geo_fp'][1]
comps={ 'fp':np.vstack([fp,level0,level1]),'mo':np.vstack([mo,np.zeros((8,mo.shape[1]))]),
        'dose':np.r_[dose,np.full(4,2.),change*10.], 'bg':np.r_[bg,np.full(8,'A375')] }
for k,v in comps.items():setattr(study,k,v);setattr(ex,k,v)
def run(c,coef):
    def step(j,s,m,ev):return cal.predict(raw(cal.core,j,s,np.full(len(j),72.),m,ev),c,coef)
    mid=step(idx0,origin,np.zeros_like(origin),0)
    answer={}
    for key,start in [('open',mid),('restart',observed[group,1]),('skip',origin),('swap',origin+(mid-origin)[[2,3,0,1]])]:
        pred=step(idx1,start,start-origin,1)
        answer[key]=pred.reshape(2,2,-1)
    return answer
new=run(conf,par['coef']);old=run(START,None)
yref=observed[:,3]-observed[:,2]
def summarize(out):
    return {k:float(np.mean((yref-(v[:,1]-v[:,0]))**2)**.5) for k,v in out.items()}
rawz=np.load(OLD/'switch.npz')
agree=float(np.max(abs(old['open'].reshape(4,-1)-rawz['open'])))
assert agree<2e-6,agree
scores={'n_samples':2,'directly_observed_pretreatment':False,'exposure_protocol_trained':'continued only, zero true switched training rows','new':summarize(new),'old':summarize(old),'zero':float(np.mean(yref**2)**.5),'old_source_max':agree}
np.savez_compressed('external-switch.npz',truth=observed,**new,**{'old_'+k:v for k,v in old.items()})
savej('external-switch.json',scores);print(scores)
