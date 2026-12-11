"""Compare static vs temporal shape of matched residual RNA states."""
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from natural_kernel import balance


def load(edges_path, static_path):
    with np.load(static_path,allow_pickle=False) as f:
        a,b,genes,cov=[f[key] for key in ("encoder_cols","score_cols","genes","cov")]
    with np.load(edges_path,allow_pickle=False) as f:
        np.testing.assert_array_equal(f["feature_names"],genes)
        field = ("background_id","group_id","source_canonical_donor_id","target_canonical_donor_id","split",
                 "source_id","target_id","trajectory_id","source_time_hours","elapsed_hours")
        meta={key:f[key] for key in field}
        cols=np.r_[a,b]
        assert not f["event"].any()
        assert (f["source_observed"][:,cols]&f["target_observed"][:,cols]).all()
        def mean(which):
            valid=f[which+"_valid"]
            dense=f[which+"_x"][:,:,cols]
            return (dense*valid[:,:,None]).sum(1)/valid.sum(1,keepdims=True)
        src,tgt=mean("source"),mean("target")
    assert np.array_equal(meta["source_canonical_donor_id"],meta["target_canonical_donor_id"])
    del meta["target_canonical_donor_id"]
    return meta,src,tgt,a,b,cov


def stage_residual(meta,src,tgt):
    study,pool,donor,role,si,ti,_,t,h = meta.values()
    datasets=np.r_[study,study]
    groups,units=np.tile(pool,2),np.tile(donor,2)
    time=np.r_[t,t+h]
    id_=np.r_[si,ti]
    fit=np.tile(role=="train",2)
    both=np.concatenate([src,tgt])
    offset=np.empty_like(both)
    for s in np.unique(study):
        for day in np.unique(time[datasets==s]):
            keep=(datasets==s)&(time==day)
            ids=np.flatnonzero(keep&fit)
            _,first=np.unique(id_[ids],return_index=True)
            ids=ids[first]
            assert ids.size
            offset[keep]=balance(groups[ids],units[ids])@both[ids]
    return np.split(both-offset,2),np.split(offset,2)


def rank8(matrix):
    return np.linalg.eigh(matrix)[1][:,-8:]


def normalize(matrix):
    return matrix/np.trace(matrix)


def ramp(initial,static,future):
    basis=initial
    for alpha in (.1,.25,.5):
        objective=(1-alpha)*static+alpha*future
        rate=.35/np.linalg.eigvalsh(objective)[-1]
        for _ in range(20):
            basis=np.linalg.qr(basis+rate*(objective@basis))[0]
    return basis@np.linalg.eigh(basis.T@objective@basis)[1]


def loss(scores):
    return np.mean(scores**2,axis=1)


def rms(errors,pool,donor):
    return float(np.sqrt(balance(pool,donor)@loss(errors)))


def run():
    root=Path("/root/autodl-tmp/lcw_corpora_20261204")
    out=Path("runs/atlas_forecast");out.mkdir(exist_ok=True)
    meta,src,tgt,a,b,cov=load(root/"large/temporal/edges.npz",Path("runs/static_atlas/geometry.npz"))
    (xr,yr),(_,y_offset)=stage_residual(meta,src,tgt)
    study,pool,donor,role,si,ti,traj,t,h=meta.values()
    for u,v in combinations(("train","val","test"),2):
        assert not (set(donor[role==u])&set(donor[role==v]) or set(pool[role==u])&set(pool[role==v]))
    pairs=[]
    for k in np.unique(traj):
        rows=np.flatnonzero(traj==k)
        rows=rows[np.argsort(t[rows])]
        for i,j in zip(rows[:-1],rows[1:]):
            if ti[i]==si[j]:
                assert role[i]==role[j] and t[i]+h[i]==t[j] and donor[i]==donor[j] and pool[i]==pool[j]
                np.testing.assert_array_equal(tgt[i],src[j])
                pairs.append((i,j))
    i,j=np.asarray(pairs).T
    train=role=="train"; test=role[i]=="test"; trainpair=train[i]
    wt=balance(pool[train],donor[train])
    w2=balance(pool[i[trainpair]],donor[i[trainpair]])
    xs_0,ys_0=xr[:,:len(a)],yr[:,:len(a)]
    read_x,read_y=xr[:,len(a):],yr[:,len(a):]
    scale=np.maximum(np.sqrt(wt@(xs_0[train]**2)),.05)
    xs,ys=xs_0/scale,ys_0/scale
    static=normalize(cov/np.outer(scale,scale))
    cross=xs[train].T@(wt[:,None]*read_y[train])
    future=normalize(cross@cross.T)
    static8=rank8(static)
    random=np.linalg.qr(np.random.default_rng(208).standard_normal(static8.shape))[0]
    bases={"random":random,"static":static8,"future":rank8(future),"joint":rank8((static+future)/2),
           "gradual":ramp(static8,static,future)}
    report,weights,predictions={}, {}, {}
    eligible=np.flatnonzero(test)
    swaps=[]
    for row in eligible:
        choices=eligible[(pool[i[eligible]]==pool[i[row]])&(t[i[eligible]]==t[i[row]])&
                         (donor[i[eligible]]!=donor[i[row]])]
        if len(choices):
            swaps.append((row,int(choices[0])))
    own,other=np.asarray(swaps,dtype=int).reshape(-1,2).T
    grouping={s:test&(study[i]==s) for s in np.unique(study)}
    grouping["all"]=test
    for name,basis in bases.items():
        z,xend=xs@basis,ys@basis
        hours=h[train]/24
        rates=[]
        for a0,a1 in zip(z[train].T,xend[train].T):
            fit=minimize_scalar(lambda r:wt@((a0*np.exp(-r*hours)-a1)**2),bounds=(0,6),method="bounded")
            assert fit.success
            rates.append(fit.x)
        rates=np.array(rates)
        def head(x,y,w):
            return np.linalg.solve(x.T@(w[:,None]*x)+.01*np.eye(x.shape[1]),x.T@(w[:,None]*y))
        reader=head(np.concatenate([z[train],xend[train]]),np.concatenate([read_x[train],read_y[train]]),np.tile(wt/2,2))
        direct=head(z[i[trainpair]],read_y[j[trainpair]],w2)
        median1=np.exp(-h[i,None]*rates/24)
        median2=np.exp(-h[j,None]*rates/24)
        mid=z[i]*median1
        updated=(mid+z[j])/2
        two=(mid*median2)@reader
        recon_mid=mid@reader
        truth1=read_x[j]
        truth2=read_y[j]
        output={"open":two,"updated":(updated*median2)@reader,"direct":z[i]@direct,
                "skip":(z[i]*median2)@reader,"common":np.zeros_like(two)}
        errors={k:x-truth2 for k,x in output.items()}
        errors["open_change"]=two-recon_mid-(truth2-truth1)
        errors["updated_change"]=output["updated"]-updated@reader-(truth2-truth1)
        report[name]={s:{k:rms(v[keep],pool[i[keep]],donor[i[keep]]) for k,v in errors.items()}
                      for s,keep in grouping.items()}
        if own.size:
            swap=(z[i[other]]*median1[own]*median2[own])@reader
            report[name]["swap"]={k:rms(e,pool[i[own]],donor[i[own]]) for k,e in
                                  (("own",errors["open"][own]),("other",swap-truth2[own]))}
        for key,array in output.items():
            predictions[name+"_"+key]=array
        predictions[name+"_state_initial"]=z[i]
        predictions[name+"_state_predicted_cut"]=mid
        predictions[name+"_state_observed_update"]=updated
        for key,array in {"basis":basis,"rate_per_24h":rates,"reader":reader,"direct":direct}.items():
            weights[name+"_"+key]=array
    np.savez_compressed(out/"weights.npz",**weights,scale=scale,static=static,future=future)
    np.savez_compressed(out/"predictions.npz",first=i,second=j,split=role[i],pool=pool[i],donor=donor[i],
                        reference=y_offset[j,len(a):],truth=read_y[j],**predictions)
    counts={s:{"test_windows":int(keep.sum()),"pools":len(set(pool[i[keep]])),"donors":len(set(donor[i[keep]])),
               "durations":[list(v) for v in sorted(set(zip(h[i[keep]],h[j[keep]])))]} for s,keep in grouping.items()}
    (out/"summary.json").write_text(json.dumps(dict(test=counts,scores=report),indent=2)+"\n")


if __name__=="__main__":
    run()
