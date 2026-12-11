"""Replay two-time states, orthogonal errors and strict-late input exclusions."""
import json
from pathlib import Path
import sys

import numpy as np

from query import archive,anchor,prepare,readout_spaces


def verify(folder,panel,static_panel):
    meta=json.loads((folder/"scores.json").read_text())
    _,_,y,static,units,_=archive(panel,static_panel)
    use=np.arange(1,len(y))
    strict=y[use].copy()
    poison=strict.copy()
    poison[:,1,1,2]=999.
    original=prepare(strict,static,units,True)
    alternate=prepare(poison,static,units,True)
    for a,b in zip(original,alternate):
        np.testing.assert_allclose(a,b,atol=0,rtol=0,equal_nan=True)
    keep,score,x,cube,valid,_,ext=original
    s1,_=readout_spaces(x,cube,valid,ext)
    s2,_=readout_spaces(alternate[2],alternate[3],alternate[4],alternate[6])
    for k in s1:
        np.testing.assert_array_equal(s1[k],s2[k])
    np.testing.assert_array_equal(anchor(strict,keep,score,True),anchor(poison,keep,score,True))

    numerical=[]
    components={}
    checked_scores=0
    checked_states=0
    verified_capacity=0
    for f in meta["folds"]:
        with np.load(folder/(f["key"]+".npz"),allow_pickle=False) as p:
            q=p["actual"][:,1]-p["actual"][:,0]-(p["anchor"][1]-p["anchor"][0])
            for name,metrics in f["results"].items():
                r=p["resid_"+name]
                err=r-q
                y=p["anchor"]+p["origin_delta"][:,None,None,:]+r[:,None]*np.array([-.5,.5])[None,:,None,None]
                residual=y[:,:,1]-p["actual"][:,:,1]
                reconstructed={"branch1":err[:,0],"branch4":err[:,1],"branch_change":err[:,1]-err[:,0]}
                for k,e in reconstructed.items():
                    value=np.mean(np.square(e),axis=1)
                    numerical.append(np.max(abs(value-metrics[k])))
                    checked_scores+=len(value)
                numerical.append(np.max(abs(np.mean(residual**2,axis=(1,2))-metrics["endpoint4"])))
                checked_scores+=len(q)
            for name,reference in f["oracles"].items():
                V=p[name+"__V"]
                rho=p[name+"__rho"]
                flat=q.reshape(len(q),-1)
                bank=np.concatenate((V.T,np.diag(rho)@V.T),axis=1)
                estimated=np.linalg.lstsq(bank.T,flat.T,rcond=1e-10)[0].T@bank
                error_flat=p["resid_"+name+"_joint"].reshape(len(q),-1)-flat
                out_of_reach=flat-estimated
                within=p["resid_"+name+"_joint"].reshape(len(q),-1)-estimated
                total=np.mean(error_flat**2,axis=1)
                component=np.mean(out_of_reach**2,axis=1)+np.mean(within**2,axis=1)
                np.testing.assert_allclose(total,component,atol=1e-13,rtol=0)
                numerical.append(np.max(abs(np.sum(flat**2,axis=1)-np.sum(out_of_reach**2,axis=1)-reference["joint_num"])))
                for u,minimum,coeff in zip(f["held"],np.mean(out_of_reach**2,axis=1),np.mean(within**2,axis=1)):
                    components.setdefault(f["mode"],{}).setdefault(name,{}).setdefault(u,[]).append((float(minimum),float(coeff)))
                for flag,tag in (("state","joint"),("early_state","early")):
                    state=p[name+"__"+flag]
                    flow=(state*np.exp(np.log(rho)/3))*np.exp(2*np.log(rho)/3)
                    pred=np.stack((state@V.T,flow@V.T),axis=1)
                    numerical.append(np.max(abs(pred-p["resid_"+name+"_"+tag])))
                    checked_states+=len(state)
                np.testing.assert_allclose(p["resid_"+name+"_early"][:,0],
                                           p["resid_"+name+"_direct_same_basis"][:,0],atol=1e-13,rtol=0)
                verified_capacity+=len(q)
    aggregated={k:{m:np.mean([np.mean(val,axis=0) for val in by.values()],axis=0).tolist()
                   for m,by in table.items()} for k,table in components.items()}
    worst=float(max(numerical))
    assert worst<1e-9
    return dict(scored_values=checked_scores,saved_states_replayed=checked_states,
                reachability_decompositions=verified_capacity,max_error=worst,
                forbidden_input_checks=len(original)+len(s1)+1,
                readout_error_components=aggregated)


if __name__=="__main__":
    print(json.dumps(verify(*(Path(x) for x in sys.argv[1:])),indent=2,allow_nan=False))
