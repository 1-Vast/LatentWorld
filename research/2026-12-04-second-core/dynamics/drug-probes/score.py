"""Score frozen prospective probe decisions against only the remaining observed candidate drugs."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

from run import loss,read


def summarize(name,folder='locked'):
    d=read(name); path=Path(folder)/(name+'-forecast.npz');z=np.load(path); records=defaultdict(lambda:defaultdict(list));disagreements=defaultdict(lambda:defaultdict(list));mask_counts=[]
    for fi in range(len(d['folds'])):
        prefix=str(fi)+'/';test,p,q=[z[prefix+k] for k in ('test','pool','menu')];assert not set(p)&set(q)
        mask_counts.extend(np.isfinite(d['y'][test][:,q]).sum(1)); reps=1 if d['rep'] is None else d['rep'].shape[2]
        for r in range(reps):
            y=d['y'][test][:,q] if reps==1 else np.delete(d['rep'][test][:,q],r,axis=2).mean(2)
            common=z[prefix+'common'];carg=np.argmax(np.where(np.isfinite(y),common,-np.inf),axis=1);commonloss=loss(common,y)[:,0]
            for tag in ['common','RNA','origin']+[k[len(prefix):] for k in z.files if k.startswith(prefix) and re.fullmatch(fr'(?:cost|variance|uniform|random\d+)-[24]-\w+-{r}(?:-(?:swapped|midskip|midswap))?',k[len(prefix):])]:
                v=z[prefix+tag];ok=np.isfinite(v).all(1);args=np.argmax(np.where(np.isfinite(y),v,-np.inf),axis=1);parts=tag.split('-');key='-'.join(parts[:3]+parts[4:]); collect=loss(v[ok],y[ok]);mat=np.c_[collect,args[ok]!=carg[ok],(commonloss[ok]>1e-10)&(collect[:,0]<=1e-10)]
                for u,values in zip(d['ids'][test][ok],mat):records[key][str(u)].append(values)
                if tag.startswith('cost-') and tag.endswith(('-swapped','-midswap')):
                    orig=z[prefix+tag.rsplit('-',1)[0]];a=np.argmax(np.where(np.isfinite(y),orig,-np.inf),axis=1);origloss=loss(orig[ok],y[ok])[:,0]
                    for u,v1,v2 in zip(d['ids'][test][ok],a[ok]!=args[ok],origloss-collect[:,0]):disagreements[key][str(u)].append([v1,v2])
    for budget in (2,4):
        models=[f'random{i:02}-{budget}-assimilated' for i in range(16)]
        for u in records[models[0]]:records[f'random-{budget}-assimilated'][u]=[np.mean([np.mean(records[m][u],axis=0) for m in models],axis=0)]
    by={m:{u:np.mean(v,axis=0).tolist() for u,v in units.items()} for m,units in records.items()}; names=['regret','top3_regret','top1_hit','top3_hit','mse','switch_from_common','correct_common_error'];avg={m:dict(zip(names,np.mean(list(vals.values()),axis=0))) for m,vals in by.items()}
    contrast={}
    for budget in (2,4):
        core=f'cost-{budget}-assimilated';rng=np.random.default_rng(772);comparators=['common','RNA',f'random-{budget}-assimilated',f'uniform-{budget}-assimilated',core+'-swapped',*[f'cost-{budget}-{m}' for m in ['ridge','svd','kernel','joint','analog']]]
        if name=='chla':comparators += [core+'-midskip',core+'-midswap']
        for cmp in comparators:
            ids=sorted(set(by[cmp])&set(by[core]));diff=np.array([by[core][u][0]-by[cmp][u][0] for u in ids]);
            if cmp in disagreements:diff=np.array([np.mean(disagreements[cmp][u],axis=0)[1] for u in ids])
            boot=diff[rng.integers(len(diff),size=(3000,len(diff)))].mean(1)
            contrast[f'{budget}/{cmp}']={'n':len(ids),'mean_delta':float(diff.mean()),'wins':int((diff<-1e-10).sum()),'losses':int((diff>1e-10).sum()),'interval':np.quantile(boot,[.025,.975]).tolist()}
    out={'source':name,'forecast_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'unique_sources':len(by['common']),'unseen_candidate_count_range':[int(min(mask_counts)),int(max(mask_counts))],
         'future_sources_by_unit':by,'summary':avg,'regret_contrasts':contrast,'same_probe_own_vs_other':{m:np.mean([np.mean(v,axis=0) for v in groups.values()],axis=0).tolist() for m,groups in disagreements.items()}}
    Path(name+'-results.json').write_text(json.dumps(out,indent=1));print(name,len(by['common']),{m:round(avg[m]['regret'],6) for m in ['common','RNA','cost-4-assimilated','random-4-assimilated','cost-4-assimilated-swapped','cost-4-kernel','cost-4-ridge','cost-4-svd','cost-4-joint','uniform-4-assimilated']})


if __name__=='__main__': summarize(sys.argv[1])
