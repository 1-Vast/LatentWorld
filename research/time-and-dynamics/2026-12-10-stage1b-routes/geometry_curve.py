"""Subsample complete training culture groups; retain all temporal schedules."""
import json,sys
from pathlib import Path
import numpy as np
from geometry_pilot import ridge


def main(root):
    a=np.load(root/'large/temporal/edges.npz'); source=a['source_x'];target=a['target_x']; sv=a['source_valid'];tv=a['target_valid']; totals={}
    for study in ('Cuomo','Jerber'):
        geo=np.load(root/'geometry'/(study+'.npz')); genes=geo['panelsel']; idx=np.flatnonzero(a['background_id']==study); roles=a['split'][idx];train=roles=='train';test=roles=='test'; ts=a['source_time_hours'][idx]; h=a['elapsed_hours'][idx];groups=a['group_id'][idx]; units=np.unique(groups[train]); x=(source[idx][:,:,genes]*sv[idx,:,None]).sum(1)/sv[idx].sum(1)[:,None];y=(target[idx][:,:,genes]*tv[idx,:,None]).sum(1)/tv[idx].sum(1)[:,None];d=y-x;f=np.c_[x,np.log1p(h),np.log1p(ts)];schedule=list(zip(ts,h));required=set(schedule);final={}; basis=geo['basis_local'][test]; saved={}
        for n in sorted({max(2,len(units)//3),max(3,2*len(units)//3),len(units)}):
            seen=set();seed_results=[]
            for seed in range(200):
                pick=tuple(sorted(np.random.default_rng(1100+seed).choice(units,n,replace=False)));mask=np.isin(groups,pick)&train
                if pick in seen or set(zip(ts[mask],h[mask]))!=required: continue
                seen.add(pick); m,s,w,oo=ridge(f[mask],d[mask]); prediction=(f[test]-m)/s@w+oo; mean=np.stack([d[mask&(ts==t)&(h==hh)].mean(0) for t,hh in zip(ts[test],h[test])]);res=prediction-mean; projection=np.einsum('ndk,nk->nd',basis,np.einsum('ndk,nd->nk',basis,res));scores={}
                for mode,value in {'common':mean,'isotropic':mean+.5*res,'local':mean+.5*(res+projection)}.items():
                    e=((value-d[test])**2).mean(1); scores[mode]=float(np.mean([np.sqrt(e[groups[test]==g].mean()) for g in np.unique(groups[test]) ]));saved[f'{n}_{seed}_{mode}']=value
                seed_results.append({'seed':seed,'groups':pick,'edges':int(mask.sum()),'scores':scores});saved[f'{n}_{seed}_weights']=w;saved[f'{n}_{seed}_offset']=oo;saved[f'{n}_{seed}_mean']=m;saved[f'{n}_{seed}_scale']=s
                if len(seen)==5 or n==len(units):break
            final[n]={'runs':seed_results,'means':{k:float(np.mean([i['scores'][k] for i in seed_results])) for k in ('common','isotropic','local')}}
        np.savez_compressed(root/'geometry'/(study+'-curve.npz'),**saved);totals[study]=final
    (root/'geometry/curve.json').write_text(json.dumps(totals,indent=2));print({s:{n:[len(v['runs']),v['means']] for n,v in z.items()} for s,z in totals.items()})

if __name__=='__main__':main(Path(sys.argv[1]))
