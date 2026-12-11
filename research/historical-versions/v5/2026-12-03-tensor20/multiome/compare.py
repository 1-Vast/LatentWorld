"""Four-donor open rollouts of stage-centered RNA and chromatin fields."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import numpy as np


DAYS=np.array([2,3,4,7,10])
DONORS=(13176,27678,31800,32606)


def load_panel(folder,donors,days):
    raw=[]; common=None; manifest=[]
    for donor,day in itertools.product(donors,days):
        path=folder/f"{donor}-{day}.npz"
        with np.load(path) as d:
            names=d["genes"].tolist()
            assert len(set(d["barcode"].tolist()))==len(d["rna_index"])==len(d["atac_index"])==96
            common=set(names) if common is None else common.intersection(names)
            raw.append((d["x"],d["a"],dict(zip(names,range(len(names))))))
            manifest.append(dict(donor=donor,day=int(day),bytes_read=int(d["transferred"]),url=str(d["source"]),
                                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    common=sorted(common)
    x=np.stack([v[:,[idx[g] for g in common]] for v,_,idx in raw]).reshape(len(donors),len(days),96,-1)
    a=np.stack([v for _,v,_ in raw]).reshape(len(donors),len(days),96,-1)
    return x,a,np.array(common),manifest


def fit(x,y):
    # Intercept-free stage-centered residual fit, unit-mass loss and ridge toward zero.
    return np.linalg.solve(x.T@x + len(x)*.5*np.eye(x.shape[1]),x.T@y)


def coordinates(cells,tr):
    avg=cells.mean(2)
    ref=avg[tr].mean(0)
    residual=avg-ref
    axis=np.linalg.svd(residual[tr].reshape(-1,avg.shape[-1]),full_matrices=False)[2][:2].T
    pivot=np.argmax(np.abs(axis),axis=0)
    axis=axis*np.sign(axis[pivot,np.arange(axis.shape[1])])
    score=residual@axis
    scale=np.maximum(score[tr].reshape(-1,2).std(0),.03)
    projection=(cells-ref[None,:,None,:])@axis / scale
    return dict(score=score/scale,ref=ref,scale=scale,axis=axis,
                cell=projection-projection.mean(2,keepdims=True),residual=residual)


def field(z,tr,days):
    src=z[tr,:-1].reshape(-1,z.shape[-1])
    vel=((z[tr,1:]-z[tr,:-1])/np.diff(days)[None,:,None]).reshape(src.shape)
    return fit(src,vel)


def run(data,folder,panel):
    donors,days=(DONORS,DAYS[[0,1,3,4]]) if panel=="four" else ((13176,31800,32606),DAYS)
    x0,a0,genes,manifest=load_panel(data,donors,days)
    arrays={};rows=[]
    for u in range(len(donors)):
        tr=np.array([i for i in range(len(donors)) if i!=u])
        active=np.argsort(-x0[tr].mean((0,1,2)),kind="stable")[:1024]
        sel=active[np.argsort(-x0[tr][:,:,:,active].var((0,1,2)),kind="stable")[:64]]
        peak=np.argsort(-a0[tr].var((0,1,2)),kind="stable")[:64]
        x=x0[:,:,:,sel].astype(float); a=a0[:,:,:,peak].astype(float)
        r=coordinates(x,tr); c=coordinates(a,tr)
        z=np.concatenate([r["score"],c["score"]],axis=2)
        z_cov=np.einsum("bthi,bthj->btij",r["cell"],c["cell"])/x.shape[2]
        wrong_cov=np.einsum("bthi,bthj->btij",r["cell"],np.roll(c["cell"],1,axis=2))/x.shape[2]
        cv=z_cov.reshape(len(donors),len(days),4); wrong_cov=wrong_cov.reshape(cv.shape)
        cref=cv[tr].mean(0); cs=np.maximum((cv[tr]-cref).reshape(-1,4).std(0),.03)
        extended=np.concatenate([z,(cv-cref)/cs],axis=-1)
        indep=np.zeros((4,4))
        indep[:2,:2]=field(z[:,:,:2],tr,days); indep[2:,2:]=field(z[:,:,2:],tr,days)
        eye=np.eye(2)
        rot=np.block([[eye,eye],[-eye,eye]])/(2.**.5)
        zz=z@rot
        rb=np.zeros((4,4));rb[:2,:2]=field(zz[:,:,:2],tr,days);rb[2:,2:]=field(zz[:,:,2:],tr,days)
        joint=field(z,tr,days); ext=field(extended,tr,days)
        proxy=fit(z[tr,:,:2].reshape(-1,2),z[tr,:,2:].reshape(-1,2))
        xa=np.concatenate([r["residual"],c["residual"]],axis=-1)
        # A full-dimensional direct map has the same start and planned interval.
        # For a given span, pool training windows with the same total duration.
        arrays[f"d{u}_genes"]=genes[sel]
        for start,end in itertools.combinations(range(len(days)),2):
            gaps=np.diff(days[start:end+1]); starts=[i for i in range(len(days)-len(gaps)) if np.array_equal(np.diff(days[i:i+len(gaps)+1]),gaps)]
            ref=r["ref"]; origin=x[u,start].mean(0)
            weight_scale=np.maximum(r["residual"][tr].reshape(-1,64).std(0),.05)
            dist=(((origin-ref[starts])/weight_scale)**2).mean(-1)
            prob=np.exp(-.5*(dist-dist.min()));prob/=prob.sum()
            def forecast(s,u_atac,mode):
                # All state statistics are relative to the candidate reference.
                rx=origin-ref[s]
                rz=(rx@r["axis"])/r["scale"]
                az=((a[u_atac,start].mean(0)-c["ref"][s])@c["axis"])/c["scale"]
                if mode=="proxy": az=rz@proxy
                initial=np.r_[rz,az]
                extra=rx-(rz*r["scale"])@r["axis"].T
                dyn=indep if mode=="independent" else (rot@rb@rot.T if mode=="rotated" else joint)
                if mode in ("cov","wrong_pairs"):
                    obs=cv if mode=="cov" else wrong_cov
                    initial=np.r_[initial,(obs[u,start]-cref[s])/cs];dyn=ext
                v=initial
                for dt in gaps:v=v+dt*v@dyn
                return ref[s+len(gaps)]+extra+(v[:2]*r["scale"])@r["axis"].T
            modes=("independent","joint","proxy","rotated","cov","wrong_pairs")
            pred={k:forecast(start,u,k) for k in modes}
            pred["uniform"]=np.mean([forecast(s,u,"joint") for s in starts],axis=0)
            pred["posterior"]=prob@np.stack([forecast(s,u,"joint") for s in starts])
            pred["nearest"]=forecast(starts[int(prob.argmax())],u,"joint")
            proxy_starts=np.stack([forecast(s,u,"proxy") for s in starts])
            pred["uniform_proxy"]=proxy_starts.mean(0)
            pred["posterior_proxy"]=prob@proxy_starts
            pred["nearest_proxy"]=proxy_starts[int(prob.argmax())]
            pred["stage_mean"]=ref[end]
            pred["carry"]=ref[end]+r["residual"][u,start]
            intervals=[(s,e) for s,e in itertools.combinations(range(len(days)),2) if days[e]-days[s]==days[end]-days[start]]
            for label,features in (("direct_rna",r["residual"]),("direct_paired",xa)):
                src=np.concatenate([features[tr,s] for s,e in intervals])
                tgt=np.concatenate([r["residual"][tr,e] for s,e in intervals])
                std=np.maximum(src.std(0),.05)
                pred[label]=ref[end]+(features[u,start]/std)@fit(src/std,tgt)
            for peer in tr: pred[f"swapped{peer}"]=forecast(start,peer,"joint")
            y=x[u,end].mean(0); tag=f"d{u}_{start}_{end}_"
            arrays[tag+"truth"]=y;arrays[tag+"phase_probability"]=prob
            for k,v in pred.items(): arrays[tag+k]=v
            scores={k:float(np.sqrt(np.mean((y-v)**2))) for k,v in pred.items()}
            scores["swapped"]=float(np.mean([scores.pop(f"swapped{j}") for j in tr]))
            rows.append(dict(donor=donors[u],start=int(days[start]),end=int(days[end]),steps=len(gaps),
                             n_start_candidates=len(starts),scores=scores))
    groups={"all":rows,"one":[v for v in rows if v["steps"]==1],"multi":[v for v in rows if v["steps"]>1],
            "ambiguous":[v for v in rows if v["n_start_candidates"]>1]}
    summary={g:{k:float(np.mean([v["scores"][k] for v in group])) for k in rows[0]["scores"]} for g,group in groups.items() if group}
    np.savez_compressed(folder/"predictions.npz",**arrays)
    (folder/"scores.json").write_text(json.dumps(dict(summary=summary,rows=rows),indent=2,allow_nan=False)+"\n")
    (folder/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(summary["multi"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("data",type=Path);p.add_argument("out",type=Path)
    p.add_argument("--panel",choices=("four","five_days"),required=True)
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    run(args.data,args.out,args.panel)
