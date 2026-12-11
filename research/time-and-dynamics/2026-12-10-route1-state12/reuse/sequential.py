"""Insert observations into the frozen composable process; tune only on validation cultures."""
from pathlib import Path
import json,sys
import numpy as np
from reuse import ALPHAS, balance, get_ref, load, metric, mu, ridge, windows,from_errors

def main(formal,external,folder):
    folder=Path(folder); weights=np.load(folder/'weights.npz')
    a=load(formal,weights['panel'],weights['readout']);b=load(external,weights['panel'],weights['readout'])
    rates=weights['rates']
    saved={};report={}
    for study in ('Cuomo','Jerber'):
        ref=(weights[study+'_time'],weights[study+'_ref'])
        def step(z,t,h):return mu(ref,t+h)+np.exp(-h[:,None]*rates)*(z-mu(ref,t))
        for d in (2,3):
            def get(z,split):
                w=windows(z,d); ix=(z['split'][w[:,0]]==split)
                if z is a:ix&=z['background_id'][w[:,0]]==study
                return w[ix]
            tr=get(a,'train');val=get(a,'val')
            if not len(tr) or not len(val):continue
            for obs in ([(1,)] if d==2 else [(1,),(2,),(1,2)]):
                key=str(d)+'_observe'+''.join(map(str,obs))
                def inputs(z,w):
                    i=w[:,0];last=w[:,obs[-1]]
                    h=z['elapsed_hours'][w].sum(1)
                    fields=[z['source'][i]]+[z['source'][w[:,k]] for k in obs]
                    return np.column_stack(fields),z['source_time_hours'][i],h,z['target'][w[:,-1]]-z['source'][last],z['group_id'][i]
                def posterior(z,w,gain,other=None):
                    start=z['source'][w[:,0]];t=z['source_time_hours'][w[:,0]].copy();s=start.copy()
                    for k,idx in enumerate(w.T):
                        if k in obs:
                            observation=z['source'][idx if other is None else other[:,k]]
                            s=s+gain*(observation-s)
                        h=z['elapsed_hours'][idx];s=step(s,t,h);t=t+h
                    return s
                x,t,h,y,g=inputs(a,tr);vx,vt,vh,vy,vg=inputs(a,val)
                scores=[]
                for alpha in ALPHAS:
                    fn,params=ridge(x,t,h,y,g,alpha)
                    scores.append((metric(fn(vx,vt,vh),vy,vg)['mean'],alpha,fn,params))
                _,alpha,fn,params=min(scores,key=lambda v:v[0])
                for k,v in enumerate(params):saved[f'{study}_{key}_ridge_{k}']=v
                ggrid=[0,.25,.5,.75,1.]
                dev={k:metric(posterior(a,val,k),a['target'][val[:,-1]],vg)['mean'] for k in ggrid}
                gain=min(dev,key=dev.get)
                for name,z in [(study,a)]+([('HUES8',b)] if study=='Cuomo' else []):
                    w=get(z,'test');i=w[:,0];end=w[:,-1];x,t,h,_,g=inputs(z,w);truth=z['target'][end];tag=name+'_'+key
                    table={'gain':gain,'dev':dev,'alpha':alpha,'windows':len(w),'groups':len(np.unique(g))}
                    def save(method,p):
                        table[method]=metric(p,truth,g);saved[tag+'_'+method]=p
                    save('stage_reference',mu(ref,t+h));save('open',posterior(z,w,0));save('own',posterior(z,w,gain));save('restart',posterior(z,w,1))
                    save('direct',z['source'][w[:,obs[-1]]]+fn(x,t,h));save('last_persistence',z['source'][w[:,obs[-1]]])
                    err=[]
                    for k in range(len(i)):
                        peers=(g!=g[k])&(t==t[k])&(z['elapsed_hours'][w]==z['elapsed_hours'][w[k]]).all(1)
                        other=w[peers];assert len(other)
                        pred=posterior(z,np.tile(w[k],(len(other),1)),gain,other)
                        saved[tag+f'_mismatch_{k}']=pred
                        err.append(np.sqrt(((pred-truth[k])**2).mean(1)).mean())
                    table['mismatch']=from_errors(np.array(err),g);report[tag]=table;saved[tag+'_windows']=w
    (folder/'sequential.json').write_text(json.dumps(report,indent=2));np.savez_compressed(folder/'sequential_arrays.npz',**saved)
    for k,t in report.items():
        print(k,t['gain'],{s:round(t[s]['mean'],5) for s in ('own','mismatch','direct','stage_reference','last_persistence','open')})

if __name__=='__main__':main(*sys.argv[1:])

