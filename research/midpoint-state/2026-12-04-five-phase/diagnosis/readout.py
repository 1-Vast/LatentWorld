"""Equal-rank and bounded extrapolation controls on the sealed source features."""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def main(root):
    results={}
    for study in ('cuomo','jerber'):
        a=np.load(root/(study+'.npz'))
        rows=defaultdict(lambda:defaultdict(list)); ratios=defaultdict(list); dims=set(); saved={}
        for item in sorted(k for k in a if k.startswith('train_')):
            f=item.split('_')[1];train=a[item];test=a['test_'+f];y=a['Y'][train]; mu=y.mean(0)
            for name in ('RNA','SE','native','random'):
                values=a[name]; center=values[train].mean(0); sd=values[train].std(0)
                z=(values-center)/np.where(sd>1e-5,sd,1)
                u,s,vt=np.linalg.svd(z[train],full_matrices=False)
                rank=int(min(24,len(train)-1,np.sum(s>1e-10))); dims.add(rank)
                radius=np.quantile(np.linalg.norm(z[train],axis=1),.95)
                qnorm=np.linalg.norm(z[test],axis=1)
                ratios[name].extend((qnorm/max(radius,1e-9)).tolist())
                bounded=z[test]*np.minimum(1.,radius/np.maximum(qnorm,1.e-9))[:,None]
                train_x=z[train]@vt[:rank].T; q=z[test]@vt[:rank].T
                ts=np.maximum(train_x.std(0),1e-10);train_x/=ts;q/=ts
                compact=q@np.linalg.solve(train_x.T@train_x+rank*np.eye(rank),train_x.T@(y-mu))+mu
                clipped=(bounded@vt.T)@((s/(s*s+z.shape[1]))[:,None]*(u.T@(y-mu)))+mu
                for mode,pred in [('matched24',compact),('bounded',clipped)]:
                    saved[f'{f}_{name}_{mode}']=pred
                    for key,v in zip(a['D'][test],np.sqrt(np.mean((pred-a['Y'][test])**2,1))):
                        rows[f'{name}_{mode}'][key].append(float(v))
        results[study]=dict(scores={k:float(np.mean([np.mean(v) for v in persons.values()])) for k,persons in rows.items()},
            fitted_ranks=sorted(dims),normalized_test_radius={k:np.quantile(v,[.5,.95,1]).tolist() for k,v in ratios.items()})
        np.savez_compressed(root/(study+'-readout.npz'),**saved)
    (root/'readout.json').write_text(json.dumps(results,indent=2))
    print(results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);main(p.parse_args().root)
