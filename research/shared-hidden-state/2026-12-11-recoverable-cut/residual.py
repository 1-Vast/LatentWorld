"""Assess a residual coordinate under a held RNA culture initiation."""

from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize_scalar


PANEL_HASH = "66cebf2e0adb4996fc74f0eae847933ed431934c18105cbb33824c051393c63f"
DAYS = 4.
KEYS = ((1,0),(1,1),(0,0),(0,1))


def ridge(x, y, penalty=.12):
    length = len(x)
    return x.T@np.linalg.solve(x@x.T+penalty*length*np.eye(length),y)


def stage_mean(data, train, batch, start, time):
    return np.stack([data[train & (batch==b),start,time].mean(axis=(0,1))
                     for b in np.unique(batch[train])]).mean(0)


def remove_core(x, basis):
    return x-(x@basis)@basis.T


def admissible(data, train, batch, half, p, scale):
    means = {key: stage_mean(data,train,batch,*key) for key in KEYS}
    x = {key: (data[:,key[0],key[1],half,:p]-mu[:p])/scale for key,mu in means.items()}
    y = {key: data[:,key[0],key[1],1-half,p:]-mu[p:] for key,mu in means.items()}
    return x,y,means


def core(x, y, basis, train):
    z = {key: a@basis for key,a in x.items()}
    left, right = (np.vstack([z[k][train] for k in keys]) for keys in (KEYS[::2],KEYS[1::2]))
    d = np.clip((left*right).sum(0)/(np.square(left).sum(0)+1e-12),.05,1.)
    head = ridge(z[0,0][train]*d, y[0,1][train],.04)
    return z, d, head


def residual_axes(data,basis,train,batch,half,p,scale,static_next):
    past, future_error, actual_cut = [], [], []
    for b in np.unique(batch[train]):
        inner = train & (batch!=b)
        val = train & (batch==b)
        x,y,_ = admissible(data,inner,batch,half,p,scale)
        z,d,reader = core(x,y,basis,inner)
        residual_b = remove_core(x[1,1],basis)
        prior = x[1,0][val] @ ridge(x[1,0][inner],residual_b[inner])
        error = (y[0,1]-(z[0,0]*d)@reader)[val]
        cut = remove_core(x[0,0][val],basis)
        past.append(prior-prior.mean(0))
        actual_cut.append(cut-cut.mean(0))
        future_error.append(error-error.mean(0))
    past, actual_cut, future_error = map(np.vstack,(past,actual_cut,future_error))
    association = actual_cut.T @ future_error/len(actual_cut)
    _,singular, span = np.linalg.svd(past,full_matrices=False)
    weight = singular**2/(singular**2+.2*len(past))
    predicted = (span.T*weight)@(span@association)
    # Each direction is an input-space coordinate outside the frozen static core.
    axes = {"static": static_next, "variance": np.linalg.svd(actual_cut,full_matrices=False)[2][0],
            "future": np.linalg.svd(association,full_matrices=False)[0][:,0],
            "recoverable": np.linalg.svd(predicted,full_matrices=False)[0][:,0]}
    diagnostics = dict(moment=np.linalg.norm(association), filtered_moment=np.linalg.norm(predicted),
                       early_rms=rms(past),cut_rms=rms(actual_cut),future_rms=rms(future_error))
    return axes,diagnostics


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def fit_generator(z,r,d,train,driven):
    zl, rl, rr = (np.concatenate([dictionary[k][train] for k in keys]) for dictionary,keys in
                  ((z,KEYS[::2]),(r,KEYS[::2]),(r,KEYS[1::2])))
    if driven:
        def objective(a):
            coupling = ridge(zl,rr-a*rl,.09)
            return np.mean((rr-a*rl-zl@coupling)**2)+.09*(coupling@coupling),coupling
        opt = minimize_scalar(lambda a: objective(a)[0],bounds=(.05,1.),method="bounded")
        assert opt.success
        a = opt.x
        step = objective(a)[1]
    else:
        a = float(np.clip((rl@rr)/(rl@rl+1e-12),.05,1.))
        step = np.zeros(len(d))
    rates = np.log(d)/DAYS
    qrate = np.log(a)/DAYS
    difference = rates-qrate
    same = np.abs(difference)<1e-8
    integral = np.empty_like(difference)
    integral[same] = a*DAYS
    integral[~same] = a*np.expm1(difference[~same]*DAYS)/difference[~same]
    generator = np.diag(np.r_[rates,qrate])
    generator[-1,:-1] = step/integral
    one = expm(generator*DAYS)
    np.testing.assert_allclose(one[-1,:-1],step,atol=1e-12,rtol=0)
    np.testing.assert_allclose(one@one,expm(generator*(2*DAYS)),atol=1e-12,rtol=0)
    return generator,one


def scores(prediction, actual):
    rema = prediction-actual
    return dict(endpoint=rms(rema),within_batch=rms(rema-rema.mean(0)),
                donor_mse=np.mean(rema**2,axis=1).tolist())


def fold(data,covariance,batch,held,half):
    train, test = batch!=held,batch==held
    p = len(covariance)
    # Scale uses only the two admissible time-series edges in the source batches.
    pooled = np.concatenate([data[train,s,t,:,:p].reshape(-1,p) for s,t in KEYS])
    scale = np.maximum(np.std(pooled,axis=0),.1)
    metric = covariance/np.outer(scale,scale)
    _, axes = np.linalg.eigh(metric)
    basis, static_next = axes[:,-8:], axes[:,-9]
    x,y,means = admissible(data,train,batch,half,p,scale)
    z,d,head = core(x,y,basis,train)
    actual = data[test,1,2,1-half,p:]-means[0,1][p:]
    pred = {"stage": np.zeros_like(actual),
            "core_open": (z[1,0][test]*d**2)@head,
            "core_observed": (z[1,1][test]*d)@head}
    prefix = ridge(x[1,0][train],x[1,1][train])
    suffix = ridge(x[0,0][train],y[0,1][train])
    pred["full_composed_direct"] = (x[1,0][test]@prefix)@suffix
    pred["full_observed_direct"] = x[1,1][test]@suffix
    boards,diag = residual_axes(data,basis,train,batch,half,p,scale,static_next)
    result,arrays = {},dict(basis=basis,actual=actual,core_d=d,core_head=head,scale=scale,
                            tested=np.flatnonzero(test),source=np.flatnonzero(train),
                            prefix_direct=prefix,suffix_direct=suffix,actual_anchor=y[1,1][test],
                            early_x=x[1,0][test],source_mean_future=means[0,1][p:])
    for name,direction in boards.items():
        direction = remove_core(direction,basis)
        direction /= np.linalg.norm(direction)
        r = {key:a@direction for key,a in x.items()}
        train_cut = np.column_stack((z[0,0],r[0,0]))
        init = np.column_stack((z[1,0][test],r[1,0][test]))
        actual_state = np.column_stack((z[1,1][test],r[1,1][test]))
        cut_truth = ((data[test,1,1,1-half,:p]-means[1,1][:p])/scale)@direction
        earlier_decoder = ridge(x[1,0][train],r[1,1][train])
        freely_predicted = x[1,0][test]@earlier_decoder
        # A compact direct suffix uses the same observation, including the extra coordinate.
        direct_head = ridge(train_cut[train],y[0,1][train],.04)
        pred[name+"_direct_observed"] = actual_state@direct_head
        for driven in (False,True):
            mode = name+("_driven" if driven else "_scalar")
            generator,transition = fit_generator(z,r,d,train,driven)
            propagated = train_cut[train]@transition.T
            last_error = y[0,1][train]-propagated[:,:-1]@head
            complement = ridge(propagated[:,-1:],last_error,.025)
            decode = np.vstack((head,complement))
            predicted_cut = init@transition.T
            observed_residual = predicted_cut.copy()
            observed_residual[:,-1] = actual_state[:,-1]
            freely = predicted_cut.copy()
            freely[:,-1] = freely_predicted
            same_donor = observed_residual.copy()
            same_donor[:,-1] = r[0,0][test]
            variants = {"open":predicted_cut,"read_residual":observed_residual,"restart":actual_state,
                        "free_prefix":freely,"swap_same_donor":same_donor}
            forecasts = {key:(state@transition.T)@decode for key,state in variants.items()}
            flat = init@(transition.T@transition.T@decode)
            np.testing.assert_allclose(forecasts["open"],flat,atol=1e-12,rtol=0)
            contribution = forecasts["read_residual"]-forecasts["open"]
            other = forecasts["open"][:,None]+(r[1,1][test][None,:]-predicted_cut[:,-1,None])[...,None]*(
                transition.T@decode)[-1]
            wrong = ~np.eye(len(init),dtype=bool)
            recorded = dict(cut_open=rms(predicted_cut[:,-1]-cut_truth),
                            cut_zero=rms(cut_truth),cut_flexible=rms(freely_predicted-cut_truth),
                            cut_directly_measured=rms(actual_state[:,-1]-cut_truth),
                            wrong_donor_endpoint=rms((other-actual[:,None,:])[wrong]),
                            residual_adjustment_rms=rms(contribution))
            result[mode] = recorded
            for key,state in variants.items():
                arrays[mode+"_state_"+key] = state
                pred[mode+"_"+key] = forecasts[key]
            arrays.update({mode+"_direction":direction,mode+"_generator":generator,mode+"_transition":transition,
                           mode+"_decoder":decode,mode+"_init":init,mode+"_observed_q":cut_truth,
                           mode+"_flexible_prefix":earlier_decoder,mode+"_wrong":other})
    for name,value in pred.items():
        arrays["pred_"+name] = value
    return dict(n=int(test.sum()),observed={k:scores(v,actual) for k,v in pred.items()},
                residual=result,source_diagnostics=diag),arrays


def main(source,out):
    assert sha256(source.read_bytes()).hexdigest()==PANEL_HASH
    with np.load(source,allow_pickle=False) as f:
        data,atlas,batch = (f[k] for k in ("samples","covariance","batch"))
    out.mkdir(parents=True,exist_ok=True)
    all_scores = {}
    for held in sorted(set(batch)):
        for half in (0,1):
            tag=f"batch{held}_half{half}"
            all_scores[tag],arrays=fold(data,atlas,batch,held,half)
            np.savez_compressed(out/f"{tag}.npz",**arrays)
    (out/"scores.json").write_text(json.dumps(all_scores,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
