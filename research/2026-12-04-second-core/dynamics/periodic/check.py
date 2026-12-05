"""Independent endpoint scoring and conditional permutations of midpoint posteriors."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from cycle import Clock, OMEGA, advance, fourier, load, split, windows


def check(study):
    z,g,phase,t,seg=load(study)
    src=np.load(study+'-forecast.npz')
    assert hashlib.sha256(Path(study+'-forecast.npz').read_bytes()).hexdigest()==Path(study+'-forecast.sha256').read_text()
    score=json.loads(Path(study+'-score.json').read_text())
    cfg=json.loads(Path('lock.json').read_text())
    tau,k=cfg['cycle']
    wx=windows(g,seg,t)
    aggregate={}; conditional={};details=[]; total=0; maximum=0.;count=0;coverage=set()
    for i,hold in enumerate(split(g,4)):
        tr=np.flatnonzero(~np.isin(g,hold))
        m=Clock(z,g,phase,t,seg,tr,wx[np.isin(wx[:,0],tr)])
        we=src[str(i)+'/windows']; ix=we[:,0]
        truth=z[we[:,2]]
        for method in score['rmse_full_and_rhythmic']:
            pred=src[str(i)+'/'+method]; keep=src[str(i)+'/rhythmic genes']
            for d in sorted(set(g[ix])):
                err=(pred[g[ix]==d]-truth[g[ix]==d])**2
                aggregate.setdefault(method,[]).append([err.mean(),err[:,keep].mean()])
        # Preserve exactly the same coarse origin, two durations and protocol segment.
        # Stronger than replacement at random. Individualization is tested at the middle, after the first update.
        a,b,c=we.T
        keys=list(zip(seg[a],m.bin[a],np.round(60*(t[b]-t[a])).astype(int),np.round(60*(t[c]-t[b])).astype(int)))
        for key in sorted(set(keys)):
            ids=np.array([j for j,x in enumerate(keys) if x==key])
            keep=[]
            for d in sorted(set(g[a[ids]])):
                r=ids[g[a[ids]]==d]
                keep.append(min(r,key=lambda j:hashlib.sha256(f'{a[j]}/{b[j]}/{c[j]}'.encode()).hexdigest()))
            if len(keep)<2:
                continue
            js=np.array(keep)
            aa,bb,cc=we[js].T
            pa,amp,w=m.distribution(aa,tau)
            phi1=advance(pa,(t[bb]-t[aa])[:,None],k*(amp-1))
            phi2=advance(phi1,(t[cc]-t[bb])[:,None],k*(amp-1))
            acoef=fourier(pa)@m.coef
            ecoef=fourier(phi2)@m.coef
            base=((w*amp)[:,:,None]*acoef).sum(1)
            carry=m.intercept+(m.z[aa]-m.intercept-base)*np.asarray(m.retain)[((t[cc]-t[aa])>=8).astype(int)]
            def dec(weights):
                return (carry+((weights*amp)[:,:,None]*ecoef).sum(1))*m.scale+m.mean
            selfp=dec(w)
            maximum=max(maximum,float(np.max(abs(selfp-src[str(i)+'/cycle'][js]))))
            # Every cyclic derangement is admissible, and their mixture has the same marginal.
            wrong=np.stack([dec(np.roll(w,shift,axis=0)) for shift in range(1,len(w))])
            pool=dec(np.broadcast_to(w.mean(0),w.shape))
            other={'own':((selfp-z[cc])**2).mean(1),'marginal prior':((pool-z[cc])**2).mean(1),
                   'permuted':((wrong-z[cc][None])**2).mean((0,2)),
                   'direct':((src[str(i)+'/direct'][js]-z[cc])**2).mean(1)}
            for method,err in other.items():
                for d,v in zip(g[aa],err):
                    conditional.setdefault(method,{}).setdefault(d,[]).append(float(v))
            total+=len(js); count+=1;coverage|=set(g[aa])
    delta=[]
    for method,err in aggregate.items():
        delta.extend(abs(np.sqrt(np.mean(err,0))-np.array(score['rmse_full_and_rhythmic'][method])))
    out={'rescored':len(delta),'max_score_difference':max(delta),
         'matched':total,'strata':count,'donors':len(coverage),'redecoded_max_difference':maximum,
         'conditional_rmse':{k:float(np.sqrt(np.mean([np.mean(v) for v in vals.values()]))) for k,vals in conditional.items()}}
    if 'permuted' in conditional:
        out['donor_wins_own_vs_wrong']=sum(bool(np.mean(v)<np.mean(conditional['permuted'][d])) for d,v in conditional['own'].items())
    return out


if __name__=='__main__':
    ans={s:check(s) for s in ('GSE48113','GSE39445','GSE113883')}
    if len(sys.argv)>1:
        replay=Path(sys.argv[1]); num=0; maximum=0.
        for s in ans.copy():
            a=np.load(s+'-forecast.npz');b=np.load(replay/(s+'-forecast.npz'))
            assert set(a)==set(b)
            for k in a:
                num+=1;maximum=max(maximum,float(np.max(abs(a[k]-b[k]))))
        ans['replay']={'arrays':num,'max_abs_difference':maximum}
    Path('verification.json').write_text(json.dumps(ans,indent=2))
    print(ans)
