"""Repair an actual v4 predicted middle state and continue the frozen v4 step."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
import torch

TRIALS = ["native"] + [f"{view}-{task}" for view in ("bias", "mean", "spread") for task in ("middle", "joint")]
PENALTIES = (.01, .03, .1, .3, 1., 3., 10.)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def mass(ids):
    _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
    w = 1. / counts[inverse]
    return torch.tensor(w / w.sum(), dtype=torch.float32)[:, None]


def mean(x, w):
    return (x * w).sum(0)


def scale(x, w):
    return mean((x - mean(x,w)).square(),w).sqrt().clamp_min(.03)


def design(x, center, sd):
    return (x - center) / sd


def ridge(x, y, w, alpha):
    """Use a unit-mass weighted training loss and a standardized design."""
    center, sd, intercept = mean(x,w), scale(x,w), mean(y,w)
    a = design(x,center,sd).double()
    if a.shape[1]:
        lhs = a.T @ (w.double()*a) + alpha * torch.eye(a.shape[1], dtype=torch.float64)
        weights = torch.linalg.solve(lhs, a.T @ (w.double()*(y-intercept).double())).float()
    else:
        weights = y.new_zeros(0,y.shape[1])
    return dict(center=center, sd=sd, b=intercept, W=weights)


def apply(fit,x):
    return fit["b"] + design(x,fit["center"],fit["sd"]) @ fit["W"]


def rmse(prediction,y,ids):
    return float(mean((prediction-y).square().mean(1,keepdim=True).sqrt(), mass(ids)))


def part(archive, stats, world, model, role):
    from src.world.trajectory import paths
    history = paths(archive,role)
    assert all(len(ix)==2 for ix in history)
    i,j = np.asarray(history).T
    a = archive.batch(i,stats,"cpu")
    b = archive.batch(j,stats,"cpu")
    protocol = archive.schedule_batch(j,"cpu")
    groups=archive.groups[i]
    out=dict(ids=groups, path=archive.data["trajectory_id"][i], weight=mass(groups))
    with torch.no_grad():
        assert all(bool(q["valid"].all()) and bool(q["observed"].all()) for q in (a["source"],b["source"],b["target"]))
        x=a["source"]["x"]
        s0=world.initial_state(a["source"])
        s1=world.step(s0,model.action(a["condition"]),model.reference(a["condition"]),
                      elapsed_hours=a["source"]["elapsed_hours"], event=a["source"]["event"])
        out.update(x=x.mean(1), ym=b["source"]["x"].mean(1), y=b["target"]["x"].mean(1),
                   s0=s0, s1=s1, obs=world.initial_state(b["source"]),
                   ztrue=world.state_mean(world.initial_state(b["target"])),
                   a=model.action(protocol["condition"]), ref=model.reference(protocol["condition"]),
                   dt=protocol["source"]["elapsed_hours"], event=protocol["source"]["event"])
        out["mean"] = torch.cat((out["x"], world.state_mean(s0)),dim=1)
        out["spread"] = torch.cat((out["mean"],x.std(1,unbiased=False),s0["z"].std(1,unbiased=False)),dim=1)
        out["bias"]=x.new_empty(len(x),0)
    return out


def second(world,d,state,shift=None,index=None):
    ix=slice(None) if index is None else index
    s={k:v[ix] for k,v in state.items()}
    if shift is not None:
        s["z"]=s["z"]+shift[ix,None,:]
    return world.step(s,d["a"][ix],d["ref"][ix],elapsed_hours=d["dt"][ix],event=d["event"][ix])


def correction(world,d,fit):
    if fit is None:
        return torch.zeros_like(world.state_mean(d["s1"]))
    return apply(fit,d[fit["view"]])


def read_state(world,readout,d,fit=None,observed=False):
    shift = None if observed else correction(world,d,fit)
    state = second(world,d,d["obs"] if observed else d["s1"],shift)
    return apply(readout,world.state_mean(state))


def fit_candidate(world,readout,d,name):
    if name=="native":
        return None
    view, task = name.split("-")
    truth = world.state_mean(d["obs"])
    delta = truth - world.state_mean(d["s1"])
    w=d["weight"]
    fit=ridge(d[view],delta,w,.1)
    fit["view"]=view
    if task=="middle":
        return fit
    start={k:fit[k].clone() for k in ("W","b")}
    fit["b"].requires_grad_(True)
    params=[fit["b"]]
    if fit["W"].numel():
        fit["W"].requires_grad_(True)
        params.append(fit["W"])
    opt=torch.optim.Adam(params,lr=.003)
    sy,sm=scale(d["y"],w),scale(truth,w)
    for _ in range(48):
        opt.zero_grad()
        mid=correction(world,d,fit)
        pred=read_state(world,readout,d,fit)
        error=pred-d["y"]
        middle=mean(((mid-delta)/sm).square(),w).mean()
        final=mean(((error-mean(error,w))/sy).square(),w).mean()
        penalty=sum((fit[k]-start[k]).square().sum() for k in start)/truth.shape[1]
        (middle+final+.1*penalty).backward()
        opt.step()
    return {k:(v.detach() if torch.is_tensor(v) else v) for k,v in fit.items()}


def selected_direct(train,dev,test,key):
    fits=[ridge(train[key],train["y"],train["weight"],alpha) for alpha in PENALTIES]
    scores=[rmse(apply(f,dev[key]),dev["y"],dev["ids"]) for f in fits]
    best=int(np.argmin(scores))
    return apply(fits[best],test[key]),dict(alpha=PENALTIES[best],dev=scores),fits[best]


def paired(lhs,rhs,seed=19):
    x=np.asarray(lhs)-np.asarray(rhs)
    rng=np.random.default_rng(seed)
    vals=x[rng.integers(len(x),size=(5000,len(x)))].mean(1)
    return dict(delta=float(x.mean()),ci95=np.quantile(vals,[.025,.975]).tolist(),wins=int((x < -1e-8).sum()))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for opt in ("core","archive","checkpoint","out"):
        parser.add_argument("--"+opt,type=Path,required=True)
    args=parser.parse_args()
    sys.path.insert(0,str(args.core))
    from src.world.trajectory import load_stepper
    from src.world.data import Archive
    from src.world.physical_time import StageClock
    from src import __version__
    torch.set_num_threads(1)
    torch.manual_seed(19)
    assert digest(args.archive)=="52272eb2456155c24100ad29d54149a11fb92bc6c482a3f31a80123816b71da7"
    assert digest(args.checkpoint)=="fbc4814a7dc23c6102dd03ea189b3fa231624047ef2986952404481cc256d535"
    args.out.mkdir(parents=True,exist_ok=True)
    archive=Archive(args.archive,"endpoint")
    model,cp,stats=load_stepper(args.checkpoint)
    world=model.world
    model.eval().requires_grad_(False)
    assert cp["stage"]=="base_transition" and __version__=="4.0.0"
    train,dev=[part(archive,stats,world,model,s) for s in ("train","val")]
    assert not set(train["ids"]) & set(dev["ids"])
    w=train["weight"]
    readout=ridge(train["ztrue"],train["y"],w,.1)
    ym=mean(train["y"],w)
    history,adapters,offsets={}, {}, {}
    arrays=dict(dev_ids=dev["ids"],dev_paths=dev["path"],dev_truth=dev["y"].numpy())
    for label in TRIALS:
        fit=fit_candidate(world,readout,train,label)
        with torch.no_grad():
            offset=ym-mean(read_state(world,readout,train,fit),w)
            pred=read_state(world,readout,dev,fit)+offset
        history[label]=rmse(pred,dev["y"],dev["ids"])
        arrays["dev_"+label]=pred.numpy()
        adapters[label],offsets[label]=fit,offset
    winner=min(history,key=history.get)
    test=part(archive,stats,world,model,"test")
    assert len(set(test["ids"]))==len(test["ids"])==7
    assert not set(test["ids"]) & (set(train["ids"])|set(dev["ids"]))
    clock=StageClock.fit(torch.stack([train["x"],train["ym"],train["y"]],1).numpy(),[264.,720.,1248.],
                         feature_names=archive.features,condition_id="Jerber")
    def clock_start(x,start):
        assert start==0 and torch.equal(x,test["x"])
        return test["s0"]
    time=clock.rollout(test["x"],[456.,528.],feature_names=archive.features,condition_id="Jerber",
                       encode=clock_start,step=lambda s,dt:world.step(s,test["a"],test["ref"],
                       elapsed_hours=dt,event=test["event"]),decode=lambda s,stage:world.state_mean(s))
    np.testing.assert_array_equal(time.probability,np.ones((7,1)))
    native_end=second(world,test,test["s1"])
    np.testing.assert_allclose(time.mean()[:,-1].numpy(),world.state_mean(native_end).numpy(),atol=1e-6)
    fit,offset=adapters[winner],offsets[winner]
    with torch.no_grad():
        base=world.state_mean(test["s1"])
        predmid=base+correction(world,test,fit)
        own=read_state(world,readout,test,fit)+offset
        measured_shift=ym-mean(read_state(world,readout,train,observed=True),w)
        preds=dict(common=ym.expand_as(own),raw_native=world.decode(native_end["z"]).mean(1),
                   calibrated_native=read_state(world,readout,test)+offsets["native"],
                   selected=own,restart=read_state(world,readout,test,observed=True)+measured_shift)
        alphas,dfit={},{}
        for label,key in (("direct_mean","mean"),("direct_spread","spread"),("direct_rna","x"),("direct_measured_middle","ym")):
            preds[label],alphas[label],dfit[label]=selected_direct(train,dev,test,key)
        swap={}
        for label,move in (("swap_displacement",predmid-world.state_mean(test["s0"])),
                           ("swap_correction",predmid-base)):
            predictions=[]
            for peer in range(len(test["ids"])):
                diff=(predmid-base) + move[peer] - move
                alt=second(world,test,test["s1"],diff)
                predictions.append(apply(readout,world.state_mean(alt))+offset)
            swap[label]=torch.stack(predictions,1)
        true_mid=world.state_mean(test["obs"])
        arrays.update(test_ids=test["ids"],test_paths=test["path"],y=test["y"].numpy(),ymean=ym.numpy(),
                      true_mid=true_mid.numpy(),raw_mid=base.numpy(),selected_mid=predmid.numpy(),
                      clock_mass=time.probability, clock_stages=time.start_stages,train_ids=train["ids"])
        for label,t in {**preds,**swap}.items():arrays[label]=t.numpy()
    errors={label:(v-test["y"]).square().mean(-1).sqrt().numpy() for label,v in preds.items()}
    for label,v in swap.items():
        sq=(v-test["y"][:,None]).square().mean(-1).sqrt().numpy()
        mask=~np.eye(len(sq),dtype=bool)
        errors[label]=sq[mask].reshape(len(sq),-1).mean(1)
    y=test["y"].numpy()
    report=dict(core_version=__version__,code_sha256=digest(__file__),archive_sha256=digest(args.archive),
                checkpoint_sha256=digest(args.checkpoint),train_groups=len(set(train["ids"])),
                validation_groups=len(set(dev["ids"])),test_groups=len(test["ids"]),winner=winner,development=history,
                clock_compatible_origins=time.start_stages.tolist(),direct_tuning=alphas,
                mid_rmse={k:rmse(v,true_mid,test["ids"]) for k,v in (("native",base),("selected",predmid))},
                rmse={k:float(v.mean()) for k,v in errors.items()},
                selected_residual_r2=float(1.-np.square(arrays["selected"]-y).sum()/np.square(arrays["common"]-y).sum()),
                paired={k:paired(errors["selected"],v) for k,v in errors.items() if k!="selected"})
    np.savez_compressed(args.out/"arrays.npz",**arrays)
    torch.save(dict(readout=readout,adapters=adapters,offsets=offsets,direct=dfit),args.out/"coefficients.pt")
    (args.out/"scores.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:report[k] for k in ("winner","rmse","mid_rmse","clock_compatible_origins")}))


if __name__=="__main__":
    main()
