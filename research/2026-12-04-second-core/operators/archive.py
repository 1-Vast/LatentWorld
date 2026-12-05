"""Save selected local-edit coefficients and check re-evaluation against the frozen run."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.linalg import cho_factor,cho_solve
import molecular as m
import ordered


def fit_selected(d,U,gate,t,v,config,cross):
    mid,end=d[3:5]
    K,Q,_=m.kernel(d,t,v)
    s=mid[t]
    scale=max(1e-12,np.square(s).sum(1).mean())
    tau,penalty=config
    h1,h2=1-np.exp(-np.array([24.,48.])/tau)
    h=np.repeat([h1,h2],len(t))
    kernel=np.block([[K,K],[K,K+s@s.T/scale]])
    factor=cho_factor(np.outer(h,h)*kernel+penalty*np.eye(len(h)))
    y=np.concatenate([s,end[t]-(1-h2)*s])
    ay=cho_solve(factor,y)
    indices=np.arange(U.shape[1])
    receiver,sender=(np.repeat(indices,len(indices)),np.tile(indices,len(indices))) if cross else (indices,indices)
    incoming=(s@U)[:,sender]*gate[t][:,receiver]
    B=np.concatenate([np.zeros_like(incoming),h2*incoming])
    solved=cho_solve(factor,B)
    output=U[:,receiver]
    normal=(B.T@solved)*(output.T@output)
    beta=cho_solve(cho_factor(normal+penalty*np.eye(len(sender))),(B*(ay@output)).sum(0))
    w=(h[:,None]*(ay-(solved*beta)@output.T)).reshape(2,len(t),-1)
    base=Q@w.sum(0)
    first=h1*base
    edit=(((first@U)[:,sender]*gate[v][:,receiver])*beta)@output.T
    prediction=(1-h2)*first+h2*(base+((first@s.T)/scale)@w[1]+edit)
    return prediction,dict(base_coef=w.sum(0),state_coef=w[1],beta=beta,sender=sender,receiver=receiver,
                           train_index=t,mid_scale=scale,tau=tau,ridge=penalty)


def run():
    here=Path(__file__).resolve().parent
    replay=Path((here/"replay-path.txt").read_text().strip())
    assert (replay/"replay.exit").read_text().strip()=="0"
    out,checks={},{}
    for stem in ("molecular","directed","order"):
        name=stem+"-predictions.npz"
        with np.load(name) as first,np.load(replay/name) as second:
            assert set(first.files)==set(second.files)
            for key in first.files:
                a,b=first[key],second[key]
                equal=np.array_equal(a,b,equal_nan=True) if np.issubdtype(a.dtype,np.number) else np.array_equal(a,b)
                assert equal,(stem,key)
            checks[stem]=len(first.files)
    d,U,gate,_=m.programs()
    out.update(programs=U,rna_origin=d[0],action=d[1],reference=d[2],mid_train_reference=d[3],gate=gate)
    max_error=0.
    for stem,cross in (("molecular",False),("directed",True)):
        configs=json.loads(Path(stem+".json").read_text())["configs"]
        with np.load(stem+"-predictions.npz") as source:
            for f,(t,v) in enumerate(m.previous.folds(d[5])):
                p,weights=fit_selected(d,U,gate,t,v,configs[f]["aligned"],cross)
                max_error=max(max_error,np.max(abs(p-source[f"{f}/aligned"])))
                out.update({f"{stem}/{f}/{k}":v for k,v in weights.items()})
    order=json.loads(Path("order.json").read_text())
    with np.load("order-predictions.npz") as source:
        for system,group in order.items():
            fixed=source[system+".truth"][:,:5]
            for kind,penalty in group["penalties"].items():
                op=ordered.Operators(fixed,kind,penalty,np.arange(3))
                for attr in ("origin","center","scale","bounds","coef"):
                    out[f"{system}/{kind}/{attr}"]=np.asarray(getattr(op,attr))
                pred=np.stack([op.roll(path) for path in ordered.schedules()])
                ref=source[system+"."+kind]
                assert np.array_equal(np.isfinite(pred),np.isfinite(ref))
                max_error=max(max_error,np.nanmax(abs(pred-ref)))
    assert max_error<1e-9
    target=Path("operator-weights.npz")
    np.savez_compressed(target,**out)
    result=dict(reproduced_prediction_arrays=checks,weight_and_reference_arrays=len(out),
                restored_prediction_max_error=max_error,weights_sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    Path("archive.json").write_text(json.dumps(result,indent=2))
    print(result)


if __name__=="__main__":
    run()
