"""Independent raw target, clock, convex lower-bound and donor-score audit."""
import hashlib
import json
from pathlib import Path

import numpy as np
from experiment import DATA


def main():
    records={}
    for study in ('strober','tcell','tcell4','sleep','rat'):
        path=Path(study)
        with np.load(DATA/(study+'.npz')) as raw:
            x=raw['x'];groups=raw['groups']
        main=json.loads((path/'summary.json').read_text());extra=json.loads((path/'diagnosis.json').read_text())
        tested=[];bound={};primal_gap=0.;checked=0;error=0.;smallest=1e9
        for fold in main['selected']:
            inp=np.load(path/f'fold{fold}-input.npz');o=np.load(path/f'fold{fold}-scores.npz')
            v=np.load(path/f'fold{fold}-diagnosis.npz');tr,te,g=inp['train'],inp['test'],inp['genes']
            assert not set(groups[tr])&set(groups[te])
            tested.extend(groups[te].tolist())
            xp=x[te][:,:,g].astype(float);target=xp[:,2:].reshape(-1,len(g)); initial=xp[:,:-2].reshape(-1,len(g))
            assert np.array_equal(target,v['truth'])
            train=x[tr][:,:,g].astype(float);mu=train.mean(0);sd=np.maximum(.05,train.reshape(-1,len(g)).std(0))
            noise=np.mean(((train-mu)/sd)**2,axis=-1);dia=np.mean(((mu[-1]-mu[0])/sd)**2)
            temp=max(.01,.025*dia,.25*np.median(noise))
            e=-np.stack([(((initial-m)/sd)**2).mean(1)/(2*temp) for m in mu[:-2]],1)
            assert np.allclose(e,o['evidence'][0],rtol=3e-10,atol=3e-10)
            candidates=o['candidates'][:,:,1].astype(float); oracle=v['hull_oracle'];err=oracle-target
            # A tangent plane of convex squared error is below the function on
            # the entire simplex. Its minimum over the simplex is a vertex value.
            upper=np.mean(err**2,1)
            tangent=upper[:,None]+2*np.mean(err[:,None,:]*(candidates-oracle[:,None,:]),axis=2)
            lower=np.sqrt(np.maximum(0,tangent.min(1)))
            primal_gap=max(primal_gap,float(np.max(np.sqrt(upper)-lower)))
            smallest=min(smallest,float((np.sqrt(upper)-lower).min()))
            for donor in groups[te]:
                select=o['ids']==donor
                bound[str(donor)]=float(lower[select].mean())
                for k,expect in extra['per_donor'][str(donor)].items():
                    actual=float(np.linalg.norm(v[k][select]-target[select],axis=1).mean()/np.sqrt(len(g)))
                    error=max(error,abs(actual-expect));checked+=1
                for k,expect in main['per_donor'][str(donor)].items():
                    for j in range(2):
                        actual=float(np.linalg.norm((o[k][select,j]-o['truth'][select,j]),axis=1).mean()/np.sqrt(len(g)))
                        error=max(error,abs(actual-expect[j]));checked+=1
        assert len(tested)==len(groups) and set(tested)==set(groups)
        assert smallest>-1e-7 and error<1e-6
        records[study]=dict(donors=len(tested),raw_sha=hashlib.sha256((DATA/(study+'.npz')).read_bytes()).hexdigest(),
                 score_comparisons=checked,max_score_error=error,oracle_upper=extra['scores']['hull_oracle'],
                 certified_lower_48h=np.mean(list(bound.values())),max_per_query_certificate_width=primal_gap,
                 fixed_direct=main['scores']['direct'][1],
                 unavoidable_gap=np.mean(list(bound.values()))-main['scores']['direct'][1])
    Path('verification.json').write_text(json.dumps(records,indent=2))
    print(json.dumps(records,indent=1))


if __name__=='__main__':
    main()
