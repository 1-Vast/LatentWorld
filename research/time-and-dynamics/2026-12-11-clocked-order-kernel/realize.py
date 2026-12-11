"""A minute-clock state realization of the frozen direct FIR, with no new labels."""

import argparse
import json
from pathlib import Path

import numpy as np

from order import AGE, KNOTS


RANKS=(2,4,6,8)


def kernels(w):
    clock=np.arange(KNOTS[-1]+1)
    n=len(KNOTS)
    axis=np.column_stack((w[:n],w[n:].reshape(n,3)))
    return np.stack([np.interp(clock,KNOTS,axis[:,i]) for i in range(4)],axis=1)


def inlet(light):
    z=np.zeros((len(light),4))
    decay=np.exp(-1/AGE)
    v=np.zeros(3)
    for t,on in enumerate(light):
        v*=decay
        if on:
            z[t]=np.r_[1.,v]
            v+=1.
    return z


def realization(markov,rank):
    rows=np.arange(60)[:,None]
    cols=np.arange(60)
    ids=rows+cols+1
    H=markov[ids].reshape(60,-1)
    H1=markov[ids+1].reshape(60,-1)
    u,s,v=np.linalg.svd(H,full_matrices=False)
    left=u[:,:rank]*s[:rank]**-.5
    right=v[:rank].T*s[:rank]**-.5
    A=left.T@H1@right
    natural_radius=float(np.max(np.abs(np.linalg.eigvals(A))))
    if natural_radius>=1:
        A*=.999/natural_radius
    B=s[:rank,None]**.5*v[:rank,:4]
    C=u[0,:rank]*s[:rank]**.5
    return A,B,C,markov[0],natural_radius,s


def exact(U,H):
    # Full finite-memory shift register, written separately from NumPy's convolution.
    buffer=np.zeros((len(H),4))
    out=[]
    for u in U:
        buffer[1:]=buffer[:-1]
        buffer[0]=u
        out.append(np.sum(H*buffer))
    return np.asarray(out)


def reduced(U,m,start=None):
    A,B,C,D,*_=m
    state=np.zeros(len(A)) if start is None else start.copy()
    observed=[]
    for u in U:
        observed.append(C@state+D@u)
        state=A@state+B@u
    return np.asarray(observed),state


def forecasts(light,weights,models=None):
    U=inlet(light)
    H=kernels(weights)
    m={k:realization(H,k) for k in RANKS} if models is None else models
    y=exact(U,H)
    check=np.sum([np.convolve(U[:,i],H[:,i])[:len(U)] for i in range(4)],axis=0)
    np.testing.assert_allclose(y,check,atol=1e-12,rtol=0)
    traces={"FIR_exact_state":y}
    for k,v in m.items():
        assay,_=reduced(U,v)
        cut=len(U)//2
        p,state=reduced(U[:cut],v)
        q,_=reduced(U[cut:],v,state)
        np.testing.assert_allclose(assay,np.r_[p,q],atol=1e-11,rtol=0)
        traces[f"state_{k}_plus_3_history"]=assay
    return traces,m


def reduced_meta(m):
    out={}
    for rank,(A,B,C,D,radius,sv) in m.items():
        eig,coordinates=np.linalg.eig(A.astype(complex))
        inv=np.linalg.inv(coordinates)
        generator=(coordinates*np.log(eig))@inv
        four=coordinates*(np.exp(.4*np.log(eig)))
        six=coordinates*(np.exp(.6*np.log(eig)))
        unit=(four@inv)@(six@inv)
        continuous=dict(generator_imaginary_max=float(np.max(np.abs(generator.imag))),
            unit_time_replay_error=float(np.max(np.abs(unit-A))),
            spectral_growth=float(np.log(np.max(np.abs(eig)))))
        out[rank]=dict(radius_unstabilized=radius,radius=float(np.max(np.abs(eig))),
            spectral_energy_fraction=float((sv[:rank]**2).sum()/(sv**2).sum()),
            real_negative_eigenvalues=int(((eig.real<0)&(np.abs(eig.imag)<1e-9)).sum()),
            continuous=continuous)
    return out


def irregular(folder,out):
    loaded={}
    for path in sorted(folder.glob("irregular_order_min*.npz")):
        with np.load(path,allow_pickle=False) as f:
            y,m=forecasts(f["light"],f["weight_direct_fir"])
            exact_peak=0.
            axes={}
            e={}
            for tag in sorted(k for k in f.files if k.endswith("_clock")):
                root=tag.removesuffix("clock")
                t=f[tag]
                idx=np.searchsorted(f["time"],t)
                truth=f[root+"truth"]
                base=idx.shape[1]-11
                g=tuple(np.diff(f[root+"events"][0]))
                for label,response in y.items():
                    v=(response[idx[:,-9:]]-response[idx[:,base]][:,None])
                    pred=v[0]-v[1]
                    if label=="FIR_exact_state":
                        err=float(np.max(np.abs(pred-f[root+"contrast_direct_fir"])))
                        exact_peak=max(exact_peak,err)
                        assert err<1e-10
                    axes[root+label]=pred
                    e.setdefault(label,{}).setdefault(g,[]).append(np.mean((pred-truth)**2))
            detail={k:float(np.mean([np.mean(v) for v in d.values()])) for k,d in e.items()}
            loaded[path.stem]=dict(mse_equal_gap_multiset=detail,exact_FIR_max=exact_peak,state_spectrum=reduced_meta(m))
            np.savez_compressed(out/path.name,**axes,**saved_matrices(m))
    aggregate={k:float(np.sqrt(np.mean([r["mse_equal_gap_multiset"][k] for r in loaded.values()])))
               for k in next(iter(loaded.values()))["mse_equal_gap_multiset"]}
    return dict(dates=loaded,rmse_equal_date_equal_gap_multiset=aggregate)


def saved_matrices(m):
    return {f"rank{k}_{n}":z for k,v in m.items() for n,z in zip(("A","B","C","D"),v)}


def paired(folder,out):
    outputs={}
    with np.load(folder/"weights.npz",allow_pickle=False) as f:
        w=f["direct_fir"]
    m={k:realization(kernels(w),k) for k in RANKS}
    np.savez_compressed(out/"binary_weights.npz",**saved_matrices(m),kernel=kernels(w))
    for p in sorted(folder.glob("*_ordered.npz")):
        with np.load(p,allow_pickle=False) as f:
            z=[forecasts(f[f"view{i}_light"],w,m)[0] for i in range(2)]
            window=[int(f[f"view{i}_probe"]) for i in range(2)]
            h=len(f["real"])
            contrast={}
            for key in z[0]:
                responses=[z[i][key][window[i]+np.arange(1,h+1)]-z[i][key][window[i]-1] for i in range(2)]
                contrast[key]=responses[0]-responses[1]
            diff=float(np.max(np.abs(contrast["FIR_exact_state"]-f["direct_fir"])))
            assert diff<1e-10
            outputs[p.stem]=dict(rmse={k:float(np.sqrt(np.mean((q-f["real"])**2))) for k,q in contrast.items()},
                                 exact_FIR_max=diff)
            np.savez_compressed(out/p.name,**contrast)
    return dict(summary=outputs,state_spectrum=reduced_meta(m))


def external(folder,out):
    outputs={}
    with np.load(folder/"weights.npz",allow_pickle=False) as f:
        w=f["direct_fir"]
    m={k:realization(kernels(w),k) for k in RANKS}
    for path in sorted(folder.glob("external_*_v*.npz")):
        with np.load(path,allow_pickle=False) as f:
            pred=forecasts(f["light"],w,m)[0]
            a,b=f["order_index"],f["factual_index"]
            factual=f["factual_truth"]
            responses={k:(y[a[:,1:]]-y[a[:,:1]]) for k,y in pred.items()}
            branch={k:d[0]-d[1] for k,d in responses.items()}
            factual_pred={k:y[b[:,1:]]-y[b[:,:1]] for k,y in pred.items()}
            err=float(np.max(np.abs(branch["FIR_exact_state"]-f["order_direct_fir"])))
            assert err<1e-10
            val=dict(rmse_order={k:float(np.sqrt(np.mean((v-f["pair"])**2))) for k,v in branch.items()},
                     rmse_factual={k:np.sqrt(np.mean((v-factual)**2,axis=0)).tolist() for k,v in factual_pred.items()},
                     exact_FIR_max=err)
            outputs[path.stem]=val
            np.savez_compressed(out/path.name,**{f"order_{k}":v for k,v in branch.items()},
                                **{f"factual_{k}":v for k,v in factual_pred.items()})
    return outputs


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for opt in ("irregular","binary","out"):
        p.add_argument("--"+opt,required=True,type=Path)
    args=p.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    result=dict(irregular=irregular(args.irregular,args.out),binary=paired(args.binary,args.out),
                external=external(args.binary,args.out))
    (args.out/"reduction.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
