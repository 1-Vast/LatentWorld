"""Compare velocity matching and endpoint fitting in exactly the same generator family."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import least_squares
from scipy.linalg import expm
from natural_kernel import balance, losses, CDF

folder = Path("runs/natural")
out = Path("runs/natural_fm")
out.mkdir(exist_ok=True)
with np.load(folder/"predictions.npz", allow_pickle=False) as f:
    p, split, group, donor, count = [f[k] for k in ("observed","split","group","donor","counts")]
tr, va, te = [split == k for k in ("train","val","test")]
x = np.concatenate([p[tr,0],p[tr,1]])
y = np.concatenate([p[tr,1],p[tr,2]])
w = np.tile(balance(group[tr],donor[tr])/2,2)
parts = []
for i in range(4):
    for j in range(4):
        if abs(i-j)==1:
            a=np.zeros((4,4)); a[i,i]=-1; a[i,j]=1
            parts.append(a)
parts=np.stack(parts)
wt=balance(group[te],donor[te])
wv=balance(group[va],donor[va])
summary, archive = {}, {}
for mode in ("velocity","endpoint"):
    candidates=[]
    for reg in (0.,.0001,.001,.01):
        def residual(rate):
            q=np.einsum("i,ijk->jk",rate,parts)
            if mode=="velocity":
                # Two Gauss nodes exactly integrate squared affine velocity residuals.
                r=np.stack([((x+t*(y-x))@q-(y-x))@CDF for t in (.5-.5/np.sqrt(3),.5+.5/np.sqrt(3))])
            else:
                r=((x@expm(q)-y)@CDF)[None]
            return np.r_[(r*np.sqrt(w[None,:,None]/(3*len(r)))).ravel(),rate*np.sqrt(reg/6)]
        sol=least_squares(residual,np.full(6,.3),bounds=(0.,np.inf),max_nfev=1000)
        if not sol.success: raise RuntimeError(sol.message)
        q=np.einsum("i,ijk->jk",sol.x,parts)
        k=expm(q)
        candidates.append((wv@losses(p[va,0]@k@k,p[va,2]),reg,k,q))
    _,reg,k,q=min(candidates,key=lambda c:c[0])
    mid=p[te,0]@k
    end=mid@k
    n=count[te,1].sum(-1,keepdims=True)
    updated=(16*mid+n*p[te,1])/(16+n)
    summary[mode]={"penalty":reg}
    for name,pred in (("open",end),("updated",updated@k),("mid",mid)):
        err=losses(pred,p[te,1 if name=="mid" else 2])
        summary[mode][name]=float(np.sqrt(wt@err))
        summary[mode][name+"_pools"]={str(g):float(np.sqrt(np.average(err[group[te]==g],weights=wt[group[te]==g]))) for g in np.unique(group[te])}
        archive[mode+"_"+name]=pred
    archive[mode+"_Q_per_hour"]=q/24
    np.testing.assert_allclose(expm(48*q/24),k@k,atol=1e-11)
np.savez_compressed(out/"replay.npz",test_rows=np.flatnonzero(te),**archive)
(out/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
