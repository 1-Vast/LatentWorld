"""Swap the marginal laws and the dependence of two held clones under the same fitted head."""
import json
from pathlib import Path
import numpy as np
import run


def couple(source, weight, margins, mass):
    # Each discrete point gets a uniform interval within its marginal ranks.
    # One uniform per point drives all genes/actions, fixing a particular
    # continuous copula extension when margins are discrete.
    keep=weight>1e-14
    source=source[keep]
    weight=weight[keep];weight=weight/weight.sum()
    keep=mass>1e-14
    margins=margins[keep];mass=mass[keep];mass=mass/mass.sum()
    order=np.argsort(source,axis=0,kind='stable')
    ends=np.cumsum(weight[order],axis=0)
    lower=np.take_along_axis(ends-weight[order],np.argsort(order,axis=0),axis=0)
    sorted_target=np.argsort(margins,axis=0,kind='stable')
    target=np.take_along_axis(margins,sorted_target,axis=0)
    target_cdf=np.cumsum(mass[sorted_target],axis=0)
    values=[];weights=[]
    for l,p in zip(lower,weight):
        cuts=(target_cdf-l)/p
        edges=np.unique(np.r_[0.,cuts[(cuts>1e-12)&(cuts<1-1e-12)],1.])
        uniform=l+p*((edges[1:]+edges[:-1])/2)[:,None]
        indices=np.stack([np.searchsorted(target_cdf[:,a],uniform[:,a]).clip(0,len(mass)-1)
                          for a in range(run.DRUGS)],axis=1)
        values.append(target[indices,np.arange(run.DRUGS)])
        weights.extend(p*np.diff(edges))
    return np.vstack(values),np.array(weights)


def main():
    reports={}
    save=Path('interchange');save.mkdir(exist_ok=True)
    for folder in sorted(Path('primary').iterdir()):
        if not folder.is_dir():continue
        by={};worst=0.;identity=0.
        for file in folder.glob('*-anchored_self.npz'):
            i,j,_=file.stem.split('-',2)
            with np.load(file) as own, np.load(folder/f'{j}-{i}-anchored_self.npz') as other:
                base=run.evaluate(run.make(own['scenarios'],own['weight']),own['target'])
                for c,source in [('own',own),('other',other)]:
                    for m,marg in [('own',own),('other',other)]:
                        for anchor in ('own_mean','raw_mean'):
                            tag=f'{c}_dependence_{m}_margins_{anchor}'
                            target=marg['scenarios']
                            if anchor=='own_mean':target=target-marg['mean']+own['mean']
                            u,w=couple(source['scenarios'],source['weight'],target,marg['weight'])
                            for a in range(run.DRUGS):
                                for val in np.unique(target[:,a]):
                                    error=abs(w[u[:,a]==val].sum()-marg['weight'][target[:,a]==val].sum())
                                    worst=max(worst,float(error))
                            pred=run.make(u,w);res=run.evaluate(pred,own['target'])
                            if c==m=='own':identity=max(identity,abs(base['energy']-res['energy']))
                            by.setdefault(tag,[]).append(res)
                            np.savez_compressed(save/f'{folder.name}-{i}-{j}-{tag}.npz',u=u,w=w)
        reports[folder.name]=dict(scores={tag:{k:float(np.mean([r[k] for r in records])) for k in records[0]
                                               if not k.startswith('pick')} for tag,records in by.items()},
                                  max_marginal_mass_error=worst,max_identity_energy_error=identity)
        assert worst<1e-9 and identity<1e-9
    Path('interchange.json').write_text(json.dumps(reports,indent=2))


if __name__=='__main__':main()
