"""Compare the same static axes on the input and output sides of response regression."""
import numpy as np
from scipy.linalg import eigh, solve

from frozen import folds, metrics, rank8, reduced, save


def ridge(x,y,q,lam):
    coef = solve(x@x.T + lam*np.eye(len(x)),y,assume_a="pos")
    return q@x.T@coef


def second(x,y,drugs,cov):
    p = rank8(cov)
    order = np.random.default_rng(20261201).permutation(x.shape[1])
    perm = p[np.ix_(order,order)]
    pred = {}
    for drug in sorted(set(drugs)):
        test = drugs==drug
        train = ~test
        xx,yy,q = x[train],y[train],x[test]
        lam = np.sum(xx**2)/xx.shape[1]
        direct = ridge(xx,yy,q,lam)
        arms = {"ridge":direct, "dynamic_rrr":reduced(xx,yy,q)}
        for name,proj in (("static",p),("perm",perm)):
            input_only = ridge(xx@proj,yy,q@proj,lam)
            arms[name+"_in"] = input_only
            arms[name+"_out"] = direct@proj
            arms[name+"_both"] = input_only@proj
        # The uncentered training early responses supply this competing rank-8 geometry.
        _,v = eigh(xx.T@xx,subset_by_index=(xx.shape[1]-8,xx.shape[1]-1))
        arms["early_in"] = ridge(xx@v,yy,q@v,lam)
        for name,value in arms.items():
            if name not in pred:
                pred[name] = np.empty_like(x)
            pred[name][test] = value
    return pred


if __name__=="__main__":
    rows=[]
    for source,target,x,y,truth,plate,drugs,doses,cov in folds():
        rows.extend(dict(r,source=source,target=target) for r in metrics(second(x,y,drugs,cov),truth,plate,doses))
    save(2,rows,{})
