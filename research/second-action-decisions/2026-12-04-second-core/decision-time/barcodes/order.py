"""Audit the reciprocal two-exposure paths, disjoint technical partitions, and commutative lower bound."""
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import jensenshannon


def composition(x):
    return x/x.sum()


def difference(x,y):
    p,q=composition(x),composition(y)
    return {"TV":float(.5*np.abs(p-q).sum()),"JSD":float(jensenshannon(p,q)**2)}


def read_noise(x,y,rng,reps=12):
    # All draws here are sequencing reads; the numbers of cells and independent
    # templates at each successive bottleneck are not known.
    use=x+y>0
    x,y=x[use],y[use]
    n=int(min(x.sum(),y.sum())//2)
    p=.5*(composition(x)+composition(y))
    checks={s:[] for s in ("true_different_orders","one_endpoint_disjoint","other_endpoint_disjoint","common_multinomial")}
    tv=lambda u,v:float(np.abs(u-v).sum()/(2*n))
    for _ in range(reps):
        ax,bx=[rng.multivariate_hypergeometric(row,n) for row in (x,y)]
        checks["true_different_orders"].append(tv(ax,bx))
        for name,row,first in (("one_endpoint_disjoint",x,ax),("other_endpoint_disjoint",y,bx)):
            second=rng.multivariate_hypergeometric(row-first,n)
            checks[name].append(tv(first,second))
        checks["common_multinomial"].append(tv(rng.multinomial(n,p),rng.multinomial(n,p)))
    return dict(depth_each=n,iterations=reps,TV={k:dict(median=float(np.median(v)),min=min(v),max=max(v))
                for k,v in checks.items()})


def main():
    entire=np.load("counts-pooled.npz")
    sample=np.load("counts-primary.npz")
    labels=entire["labels"].tolist()
    assert labels==sample["labels"].tolist()
    master={g:i for i,g in enumerate(entire["genes"])}
    primary=np.zeros_like(entire["reads"])
    primary[:,[master[g] for g in sample["genes"]]]=sample["reads"]
    raw=entire["reads"]
    rest=raw-primary
    assert rest.min()>=0
    metadata=json.loads(Path("source-pooled.json").read_text())["counts_per_biological_condition"]
    b=raw[0]>=2
    def reduce(x):
        return np.r_[x[b], x[~b].sum()]
    result={}
    rng=np.random.default_rng(241204)
    for a,c in combinations(labels[1:4],2):
        f,r=a+"to"+c,c+"to"+a
        i,j=labels.index(f),labels.index(r)
        dif=difference(raw[i],raw[j])
        shared=reduce(raw[0]).astype(float)+1e-5
        wa=(reduce(raw[labels.index(a)])+.01)/shared
        wc=(reduce(raw[labels.index(c)])+.01)/shared
        ac=composition(composition(shared*wa)*wc)
        ca=composition(composition(shared*wc)*wa)
        midpoint=.5*(composition(raw[i])+composition(raw[j]))
        zero=.5*(difference(raw[i],midpoint)["TV"]+difference(raw[j],midpoint)["TV"])
        assert abs(zero-dif["TV"]/2)<1e-10
        technical={}
        for k,n in ((i,f),(j,r)):
            technical[n]=dict(libraries=metadata[n])
            if metadata[n]>1:
                technical[n]["own_single_vs_rest"]=difference(primary[k],rest[k])
            else:assert rest[k].sum()==0
        row={"conditions":[f,r],"all_registered":dif,"baseline_and_other":difference(reduce(raw[i]),reduce(raw[j])),
             "exact_common_output_min_mean_TV":zero,"exact_common_output_min_mean_KL":dif["JSD"],
             "single_file_downsample_source":difference(primary[i],primary[j]),"technical":technical,
             "fixed_multipliers_max_commutation_difference":float(np.max(np.abs(ac-ca)))}
        mid_a,mid_b=raw[labels.index(a)],raw[labels.index(c)]
        row["first_stage_difference"]=difference(mid_a,mid_b)
        row["read_resampling"]=read_noise(raw[i],raw[j],rng)
        row["each_terminal_vs_correct_first_TV"]=[difference(raw[i],mid_a)["TV"],difference(raw[j],mid_b)["TV"]]
        row["each_terminal_vs_opposite_first_TV"]=[difference(raw[i],mid_b)["TV"],difference(raw[j],mid_a)["TV"]]
        if rest[i].sum()>0 and rest[j].sum()>0:
            row["remaining_files_only"]=difference(rest[i],rest[j])
        result[a+" versus "+c]=row
    Path("order.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
