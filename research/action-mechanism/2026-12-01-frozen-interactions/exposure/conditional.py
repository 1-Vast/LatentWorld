"""Remove train-only dose means; challenge the condition identity at a fixed dose."""
import numpy as np

from frozen import folds, metrics, rank8, reduced, rms, save
from transfer import ridge


def center(x,y,doses,train):
    xm = np.empty_like(x)
    ym = np.empty_like(y)
    for dose in sorted(set(doses)):
        subset = doses==dose
        xm[subset] = x[train & subset].mean(0)
        ym[subset] = y[train & subset].mean(0)
    return x-xm,y-ym,ym


def third(x,y,drugs,doses,cov,truth,plates):
    p = rank8(cov)
    order = np.random.default_rng(20261201).permutation(x.shape[1])
    perm = p[np.ix_(order,order)]
    names = ["dose","static_in","full","dynamic_rrr","perm_in","pairoff_match","pairoff_swap"]
    pred = {name:np.empty_like(x) for name in names}
    swap_rmse = np.empty(len(x))
    chemicals = sorted(set(drugs))
    for i,drug in enumerate(chemicals):
        test = drugs==drug
        train = ~test
        xx,yy,base = center(x,y,doses,train)
        lam = np.sum(xx[train]**2)/xx.shape[1]
        static_all = ridge(xx[train]@p, yy[train], xx@p, lam)+base
        pred["static_in"][test] = static_all[test]
        pred["dose"][test] = base[test]
        pred["full"][test] = ridge(xx[train],yy[train],xx[test],lam)+base[test]
        pred["dynamic_rrr"][test] = reduced(xx[train],yy[train],xx[test])+base[test]
        pred["perm_in"][test] = ridge(xx[train]@perm,yy[train],xx[test]@perm,lam)+base[test]
        for j in np.flatnonzero(test):
            decoys = (doses==doses[j]) & ~test
            assert decoys.sum()==46
            swap_rmse[j] = rms(static_all[decoys]-truth[j]).mean()
        rival = drugs==chemicals[(i+1)%len(chemicals)]
        train2 = ~(test | rival)
        xx,yy,base = center(x,y,doses,train2)
        lam = np.sum(xx[train2]**2)/xx.shape[1]
        idx = np.flatnonzero(test)
        alternative = [np.flatnonzero(rival & (doses==doses[j])).item() for j in idx]
        test_x = np.concatenate([xx[idx],xx[alternative]])
        values = ridge(xx[train2]@p,yy[train2],test_x@p,lam)
        pred["pairoff_match"][test] = values[:len(idx)]+base[test]
        pred["pairoff_swap"][test] = values[len(idx):]+base[test]
    return pred,{plate:float(swap_rmse[plates==plate].mean()) for plate in sorted(set(plates))}


if __name__=="__main__":
    rows, diagnostics = [], {}
    for source,target,x,y,truth,plates,drugs,doses,cov in folds():
        pred,decoys = third(x,y,drugs,doses,cov,truth,plates)
        rows.extend(dict(r,source=source,target=target) for r in metrics(pred,truth,plates,doses))
        diagnostics[source+"_46_same_dose_decoys"] = decoys
    save(3,rows,diagnostics)
