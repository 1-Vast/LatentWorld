"""Structural identifiability, unanchored real data, condition shift, and production rollout."""
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from scipy.special import softmax
from panels import SOURCE,panels
from time_adapter import fit_clock,interpolate,TimeAdapter
from experiment import seeds,rmse

ROOT=Path(__file__).resolve().parent


def native():
    import torch
    arch=SOURCE/"project/research/2026-12-02-core-integration/architecture"
    sys.path.insert(0,str(arch))
    from compare import Arm,Predictor
    f=np.load(SOURCE/"development-panels.npz")
    out={}
    for name in ("Cuomo","Jerber"):
        sched=np.r_[0.,np.cumsum(f[name+"_hours"].astype(float))]
        x=f[name+"_x"];role=f[name+"_split"];train=x[role=="train"];held=x[role=="test"]
        g=f[name+"_group"][role=="test"]
        q,labels=seeds(train,sched,"full")
        model=fit_clock(q,labels,unit="hour");model.save(ROOT/"weights"/(name+"_native_clock.npz"))
        net=Predictor(Arm("native"),torch.from_numpy(train))
        weight=arch/(name+"-native-19.pt")
        net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True));net.eval()
        shutil.copyfile(weight,ROOT/"weights"/weight.name)
        pairs=[(i,j) for i in range(len(sched)) for j in range(i+1,len(sched))]
        truth=held[:,[j for i,j in pairs]];outcomes={};counts=[];decisions=[];traces={}
        with torch.no_grad():
            for i,j in pairs:
                elapsed=sched[j]-sched[i];src=held[:,i];batch=torch.from_numpy(src)
                candidates=[(k,l) for k,l in pairs if np.isclose(sched[l]-sched[k],elapsed)]
                counts.append(len(candidates))
                logs=model.evidence(src,(sched[[k for k,l in candidates]]-sched[0])/model.span)
                mass=softmax(logs,axis=1)
                ident=candidates.index((i,j));decisions.extend(mass.argmax(1)==ident)
                forecasts=[]
                for k,l in candidates:
                    z=net.start(batch,k)
                    for s in range(k,l):
                        h=torch.full((len(batch),),float(sched[s+1]-sched[s]),dtype=batch.dtype)
                        z=net.step(z,h)
                    forecasts.append(net.output(z,l).numpy())
                pred=np.stack(forecasts,1)
                traces[f"mass_{i}_{j}"]=mass
                for key,value in dict(known=pred[:,ident],duration=pred.mean(1),
                    rna=np.einsum("nk,nkg->ng",mass,pred),hard=pred[np.arange(len(src)),mass.argmax(1)],
                    swapped=np.einsum("nk,nkg->ng",mass[:,::-1],pred)).items():
                    outcomes.setdefault(key,[]).append(value)
        arr={k:np.stack(v,1) for k,v in outcomes.items()}
        scores={k:rmse(v,truth,g,pairs) for k,v in arr.items()}
        amb=np.array(counts)>1
        ambiguous={k:rmse(v[:,amb],truth[:,amb],g,None) for k,v in arr.items()} if amb.any() else {}
        np.savez_compressed(ROOT/"predictions"/(name+"_native.npz"),**arr,**traces,truth=truth,group=g,pairs=pairs,counts=counts)
        each={str(u):{k:rmse(v[g==u],truth[g==u],g[g==u],pairs) for k,v in arr.items()} for u in np.unique(g)}
        out[name]=dict(scores=scores,ambiguous=ambiguous,counts=counts,source_accuracy=float(np.mean(decisions)),by_group=each)
    return out


def warp(p):
    m=TimeAdapter.load(ROOT/"weights"/(p.key+"_ends_mixed.npz"))
    query=p.test[:,0].astype(float)
    target=p.test[:,1:-1].astype(float)
    h=(p.times[1:-1]-p.times[0])/m.span
    if not len(h):return {}
    def inv(v,c):return 2*v/(1+c+np.sqrt((1+c)**2-4*c*v))
    pred={};invariance=[]
    ref=m.curve;u=m.grid
    for c in (-.7,0.,.7):
        w=u+c*u*(1-u)
        restored=interpolate(inv(w,c),u,ref)
        invariance.append(float(abs(restored-ref).max()))
        expected=interpolate(inv(h,c),u,ref)
        pred[str(c)]=expected[None]+2.**(-h[None,:,None])*(query-ref[0])[:,None]
    np.savez_compressed(ROOT/"predictions"/(p.key+"_warp.npz"),truth=target,group=p.group,**pred)
    return dict(path_invariance=max(invariance),scores={k:rmse(v,target,p.group,None) for k,v in pred.items()},
                future_disagreement=float(np.sqrt(np.mean((pred["-0.7"]-pred["0.7"])**2))))


def shifted(pan):
    scores={}
    for src,dest in (("wot_2i","wot_serum"),("wot_serum","wot_2i")):
        a,b=pan[src],pan[dest]
        assert np.array_equal(a.times,b.times)
        pairs=[(i,j) for i in range(len(b.times)) for j in range(i+1,min(i+5,len(b.times)))]
        truth=b.test[:,[j for i,j in pairs]]
        pred={}
        for label,donor in (("shared_weights",a),("own_reference",b)):
            model=TimeAdapter.load(ROOT/"weights"/(donor.key+"_full_anchors.npz"))
            pred[label]=np.stack([model.advance(model.start(b.test[:,i]),b.times[j]-b.times[i],"day").mean()
                                  for i,j in pairs],1)
        tag=src+"_to_"+dest
        np.savez_compressed(ROOT/"predictions"/(tag+".npz"),**pred,truth=truth,group=b.group,pairs=pairs)
        scores[tag]={k:rmse(v,truth,b.group,pairs) for k,v in pred.items()}
    return scores


def static():
    path=Path("/root/autodl-tmp/lcw_joint_20261202/state/bmmc_panel.npz")
    data=np.load(path);site=data["site"];held=np.unique(site)[-1]
    te=site==held;tr=(~te)&~np.isin(data["donor"],data["donor"][te])
    raw=data["rna"];cols=np.argsort(-raw[tr].var(0),kind="stable")[:128]
    model=fit_clock(raw[tr][:,cols])
    scores=model.phase(raw[te][:,cols])
    refused=False
    try:model.advance(1,unit="hour")
    except ValueError:refused=True
    assert refused and not model.oriented
    np.savez_compressed(ROOT/"weights/bmmc.npz",center=model.center,scale=model.scale,axis=model.axis,
                        lo=model.lo,hi=model.hi,cols=cols)
    np.savez_compressed(ROOT/"predictions/bmmc.npz",coordinate=scores,mirror=1-scores,rows=data["rows"][te])
    return dict(train=int(tr.sum()),test=int(te.sum()),held_site=str(held),quantiles=np.quantile(scores,[.1,.5,.9]).tolist(),
                unit=model.unit,oriented=model.oriented,physical_query_refused=refused)


if __name__=="__main__":
    pan={p.key:p for p in panels()}
    result=dict(native=native(),warp={k:warp(p) for k,p in pan.items()},cross=shifted(pan),static=static())
    (ROOT/"challenges.json").write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!="warp"}))
