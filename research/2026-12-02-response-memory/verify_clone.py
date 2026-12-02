"""Reconstruct source endpoints, branch scores, frozen decisions and neural paths."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch


DATA = Path("/root/autodl-tmp/lcw_stage3_evidence_20261202c/inputs/eval-panel.npz")
V4 = Path("/root/autodl-tmp/lcw_v4_integration_20261202/run")
HASH = "853f3eab60a2a0f1fed28ef7529335fb4d5542f86e5a132fcb27fbe7adfa5719"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def contrast(a):
    return a[:,0,:]-a[:,1,:]


def error(y,p):
    return np.sqrt(np.mean(np.square(y-p),axis=-1))


class Replay:
    """Independent NumPy inference using only a frozen tensor state_dict."""
    def __init__(self, path, config):
        self.w={k:v.double().numpy() for k,v in torch.load(path, map_location="cpu",weights_only=True).items()}
        self.c=config

    def linear(self,x,name):
        return x@self.w[name+".weight"].T+self.w[name+".bias"]

    def encode(self,x,mean):
        v=(x-mean)/self.w["scale"]
        basis=self.w["basis"]
        if self.c["denoise_input"]:
            v=(v@basis)@basis.T
        return np.tanh(self.linear(v,"enc"))+self.c["anchor"]*np.tanh(v@basis[:,:self.c["rank"]])

    def step(self,z,t0,dt):
        sign=np.array([-1.,1.])[:,None]
        condition=np.c_[sign,np.full((2,1),dt/48.),np.full((2,1),t0/48. if self.c["start_clock"] else 0.)]
        znew=self.linear(z,"dynamics")+self.linear(condition,"condition")
        znew+=self.c["interaction"]*sign*self.linear(z,"gate")
        return self.c["carry"]*z+np.tanh(znew)

    def decode(self,z):
        return self.w["emean"]+self.c["amplitude"]*self.linear(z,"decode")

    def continuation(self,z):
        return contrast(self.decode(self.step(z,96.,48.)))


def paired(delta):
    d=delta[np.isfinite(delta)]
    sampled=np.random.default_rng(481).choice(d,(5000,len(d)))
    return dict(n=len(d),difference=float(d.mean()),wins=int((d < -1e-10).sum()),
                ties=int((abs(d)<=1e-10).sum()),ci95=np.percentile(sampled.mean(axis=1),[2.5,97.5]).tolist())


def avg_other(mat):
    a=mat.copy()
    np.fill_diagonal(a,np.nan)
    c=np.isfinite(a).sum(1)
    return np.divide(np.nansum(a,axis=1),c,out=np.full(len(a),np.nan),where=(c>0))


def ridge(x,y,q):
    center=x.mean(0)
    scale=np.maximum(x.std(0),.05)
    a,b=(x-center)/scale,(q-center)/scale
    # Primal system; run script uses the kernel/dual system.
    coef=np.linalg.solve(a.T@a+4*x.shape[1]*np.eye(x.shape[1]),a.T@(y-y.mean(0)))
    return b@coef+y.mean(0)


def verify(data,directory,v4):
    receipt=read(directory/"receipt.json")
    assert receipt["script_sha"]==digest(Path(__file__).with_name("clone_study.py"))
    assert digest(data)==HASH==receipt["data_sha"]
    with np.load(data,allow_pickle=False) as d:
        count,ids,x,genes=d["count"],d["clone"],d["x"],d["gene"]
        both4=np.all(count[:,1:3]>0,axis=1)
        both6=np.all(count[:,3:5]>0,axis=1)
        kept=(count[:,0]>0)&(both4|both6)
        ids,x,mid,end=ids[kept],x[kept],both4[kept],both6[kept]
    which=np.full(len(ids),-1,int)
    for tag in np.unique(mid.astype(int)*2+end):
        eligible=np.where(mid.astype(int)*2+end==tag)[0]
        eligible=sorted(eligible,key=lambda ix:sha256(("v4-outer/"+str(ids[ix])).encode()).hexdigest())
        which[eligible]=np.arange(len(eligible))%5
    assert np.all(which>=0) and mid.sum()==114 and end.sum()==44 and (end&mid).sum()==15
    frozen=read(directory/"frozen.json")
    observed=read(directory/"results.json")
    decisions={m:[[] for _ in range(20)] for m in ("open","direct")}
    error_list=[]
    all_units=[]
    fold_summaries={}
    max_reconstruction=0.

    def close(a,b,tol=1e-10):
        np.testing.assert_allclose(a,b,rtol=0,atol=tol,equal_nan=True)

    for f in range(5):
        sub=directory/f"fold{f}"
        pool=which!=f
        test=(which==f)&end
        valid=(which==(f+1)%5)&end
        valid_y=contrast(x[valid,3:5])
        for route in ("open","direct"):
            log=read(sub/f"{route}-trace.json")
            with np.load(sub/f"{route}-dev.npz",allow_pickle=False) as dev:
                np.testing.assert_array_equal(dev["ids"],ids[valid])
                close(valid_y,dev["y"])
                parent=dev["base"]
                supported_config={}
                for n,entry in enumerate(log,1):
                    prop=dev[f"r{n:02}"]
                    dx=float(np.abs(parent-prop).max())
                    v=float(error(valid_y,prop).mean())
                    base=float(error(valid_y,parent).mean())
                    assert dx>1e-10 and n==entry["round"] and entry["accept"]==(v<base-1e-10)
                    close((dx,v,base),(entry["activity"],entry["candidate"],entry["parent"]))
                    assert (entry["setting"],entry["value"])==tuple(receipt["rounds"][n-1])
                    if supported_config:
                        assert all(entry["config"][k]==val for k,val in supported_config.items() if k!=entry["setting"])
                    if entry["accept"]:
                        parent=prop
                        supported_config.update(entry["config"])
                    decisions[route][n-1].append([int(entry["accept"]),dx,v-base])
                assert len(log)==20
                assert all(frozen[str(f)][route][k]==v for k,v in supported_config.items())
        with np.load(sub/"test.npz",allow_pickle=False) as h:
            np.testing.assert_array_equal(h["ids"],ids[test])
            np.testing.assert_array_equal(h["train_ids"],ids[pool])
            np.testing.assert_array_equal(h["genes"],genes)
            np.testing.assert_array_equal(h["mid_ok"],mid[test])
            close(h["origin"],x[test,0])
            close(h["observed_mid"],np.where(mid[test,None,None],x[test,1:3],np.nan))
            y=contrast(x[test,3:5])
            close(y,h["y"])
            train_y=contrast(x[pool&end,3:5])
            close(h["common"],np.broadcast_to(train_y.mean(0),y.shape))
            close(h["ridge"],ridge(x[pool&end,0],train_y,x[test,0]),2e-10)
            teach=np.full_like(y,np.nan)
            teach[mid[test]]=ridge(contrast(x[pool&mid&end,1:3]),contrast(x[pool&mid&end,3:5]),contrast(x[test&mid,1:3]))
            close(h["teacher"],teach,2e-10)
            with np.load(v4/f"clone-fold{f}"/"test.npz",allow_pickle=False) as previous:
                np.testing.assert_array_equal(previous["ids"],ids[test])
                close(h["v4_stage"],previous["stage"][:,0])
                close(h["v4_direct"],previous["direct"][:,0])
            for name in ("open","direct","direct_matched"):
                cfg=frozen[str(f)]["open" if name=="direct_matched" else name]
                m=Replay(sub/(name+".pt"),cfg)
                close(m.w["xmean"],x[pool,0].mean(0),8e-7)
                close(m.w["mmean"],x[pool&mid,1:3].mean(0),8e-7)
                close(m.w["emean"],x[pool&end,3:5].mean(0),8e-7)
                z0=np.repeat(m.encode(x[test,0],m.w["xmean"])[:,None],2,axis=1)
                z4=m.step(z0,48.,48.)
                pred=m.continuation(z4) if name=="open" else contrast(m.decode(m.step(z0,48.,96.)))
                close(pred,h[name],3e-6)
                max_reconstruction=max(max_reconstruction,float(np.max(abs(pred-h[name]))))
                if name=="open":
                    close(z4,h["z4"],3e-6)
                    close(m.w["mmean"]+m.linear(z4,"decode"),h["predicted_mid"],3e-6)
                    valid_mid=mid[test]
                    restart=np.full_like(pred,np.nan)
                    restart[valid_mid]=m.continuation(m.encode(x[test&mid,1:3],m.w["mmean"]))
                    close(h["observed_restart"],restart,3e-6)
                    shared=z4.mean(1,keepdims=True)
                    centered=z4-shared
                    step_change=z4-z0
                    whole=np.stack([m.continuation(np.broadcast_to(z4[j],z4.shape)) for j in range(len(y))],axis=1)
                    only_diff=np.stack([m.continuation(shared+centered[j]) for j in range(len(y))],axis=1)
                    # Destination i keeps its own observed D2 encoding. The donor supplies both first-step changes.
                    only_change=np.stack([m.continuation(z0+step_change[j]) for j in range(len(y))],axis=1)
                    close(whole,h["swap_pred"],3e-6)
                    close(only_diff,h["contrast_swap_pred"],3e-6)
                    close(only_change[np.arange(len(y)),np.arange(len(y))],pred,3e-6)
            errs={k:error(y,h[k]) for k in ("common","ridge","v0","open","direct","direct_matched","teacher","observed_restart","v4_stage","v4_direct")}
            errs["swap_pred"]=avg_other(error(y[:,None],h["swap_pred"]))
            errs["contrast_swap_pred"]=avg_other(error(y[:,None],h["contrast_swap_pred"]))
            errs["own_start_peer_change"]=avg_other(error(y[:,None],only_change))
            for k in ("teacher","observed_restart"):
                wrong=avg_other(error(y[:,None],h[k][None]))
                errs[k+"_wrong"]=np.where(mid[test],wrong,np.nan)
            error_list.append(errs)
            all_units.extend(dict(id=str(i),open=float(o),own_start_peer_change=float(q))
                             for i,o,q in zip(ids[test],errs["open"],errs["own_start_peer_change"]))
            fold_summaries[str(f)]={k:float(v.mean()) for k,v in errs.items() if np.isfinite(v).all()}

    losses={k:np.concatenate([e[k] for e in error_list]) for k in error_list[0]}
    for name,baseline in observed["rmse"].items():
        close(np.nanmean(losses[name]),baseline)
    for name,baseline in observed["comparisons"].items():
        if name.endswith("_own_minus_wrong"):
            key=name.removesuffix("_own_minus_wrong")
            delta=losses[key]-losses[key+"_wrong"]
        else:
            delta=losses["open"]-losses[name]
        comp=paired(delta)
        for k,v in comp.items():close(v,baseline[k])
    def ranges(values):
        a=np.asarray(values)
        return dict(accepted=int(a[:,0].sum()),active=int((a[:,1]>1e-10).sum()),
                    max_abs_change_range=[float(a[:,1].min()),float(a[:,1].max())],
                    candidate_minus_parent_range=[float(a[:,2].min()),float(a[:,2].max())])
    delta=losses["open"]-losses["own_start_peer_change"]
    return dict(fingerprint=HASH,active_comparisons=sum(len(du) for rr in decisions.values() for du in rr),
                n_test=len(all_units),n_paired_mid=int((mid&end).sum()),max_endpoint_difference=max_reconstruction,
                round_summary={r:[ranges(v) for v in vv] for r,vv in decisions.items()},
                held_out_folds=fold_summaries,
                own_start_peer_change=dict(definition="Keep recipient z2 and replace paired z4-z2 by another same-fold clone's changes",
                    rmse=float(losses["own_start_peer_change"].mean()),open_minus_swap=paired(delta),units=all_units))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data",type=Path,default=DATA)
    ap.add_argument("--v4",type=Path,default=V4)
    ap.add_argument("--out",type=Path,required=True,help="Frozen clone study output folder")
    ap.add_argument("--write",type=Path,required=True)
    args=ap.parse_args()
    result=verify(args.data,args.out,args.v4)
    args.write.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf8")
    print(result["active_comparisons"],result["max_endpoint_difference"],result["own_start_peer_change"]["open_minus_swap"])
