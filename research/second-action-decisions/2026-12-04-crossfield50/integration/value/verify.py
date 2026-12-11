"""Independently score archived choices and verify positive-observation integration."""
from pathlib import Path
import pickle
import json
from math import erf
import numpy as np
import run


def main():
    report={}
    for tag in ('CHLA9','A673','PDO'):
        d=run.read_panel(tag)
        f=Path('primary')/tag/'full.pkl'
        assert f.read_bytes()==(Path('repeat')/tag/'full.pkl').read_bytes()
        states,records=pickle.loads(f.read_bytes())
        worst=0.;loss_error=0.;observed=0;labelchecks=0;mx=0.
        checked={}
        for sid,(fold,i,j,side,k,tr,menu,probes,w,u,noise,floor,v,chosen,var) in enumerate(states):
            assert len(set(menu)&set(probes.ravel()))==0
            assert d['stage'][i]==d['stage'][j] and len(set(d['ids'][[i,j]])&set(d['ids'][tr]))==0
            pa,pb=probes[chosen]
            sd=np.sqrt(noise[pa]+noise[pb]+floor*floor)
            probabilities=np.array([np.clip(.5*(1+erf((a[pa]-a[pb])/(sd*np.sqrt(2.)))),1e-8,1-1e-8) for a in u])
            probs=np.array([1-probabilities,probabilities])
            masses=(probs*w).sum(1)
            posterior=((probs*w)@u[:,menu])/masses[:,None]
            before=w@u[:,menu]
            fresh=masses@posterior
            expected=float(masses@np.max(posterior,axis=1)-max(before))
            worst=max(worst,float(np.max(abs(fresh-before))),abs(v[chosen]-expected))
            checked[sid]=(menu,probes[chosen],i,j,int(np.argmax(before)),posterior.argmax(1))
            if k=='mid':
                fit=run.ARCHIVE/'primary'/tag/fold
                with np.load(fit) as archived:
                    base=archived['direct'][np.flatnonzero(archived['query']==i).item()]
                mx=max(mx,float(np.max(abs(w@u-base))))
        for sid,r,name,choices,z,zw,vals in records:
            menu,probe,i,j,base,actions=checked[sid]
            future=d['rep'][i,menu]
            if tag=='PDO':future=np.nanmean(future,axis=1)
            else:future=np.mean(np.delete(future,r,axis=1),axis=1)
            cost=float(np.mean(future.max()-future[choices]))
            gain=float(future.max()-future[base]-cost)
            loss_error=max(loss_error,abs(cost-vals[0]),abs(gain-vals[1]))
            observed+=2
            if name in ('voi','swapped'):
                ix=i if name=='voi' else j
                asked=d['rep'][ix,probe]
                values=np.nanmean(asked,axis=1) if tag=='PDO' else asked[:,r]
                answer=int(values[0]>values[1])
                assert (z if name=='voi' else zw)==answer
                assert abs(future[actions[answer]]-future[choices[0]])<1e-10
                labelchecks+=1
        assert max(worst,mx,loss_error)<2e-10
        report[tag]=dict(scenarios=len(states),policy_predictions=len(records),independent_scores=observed,
                         real_probe_signs=labelchecks,identical_replay=True,max_posterior_or_value_error=worst,
                         max_anchor_error=mx,max_loss_error=loss_error)
    Path('verification.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
