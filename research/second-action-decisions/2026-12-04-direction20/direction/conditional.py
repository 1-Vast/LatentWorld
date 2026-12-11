"""Post-primary attribution of common temporal direction and donor-specific innovation."""
import json
import sys
from pathlib import Path
import numpy as np

from experiment import adjust,cosine,load,ridge,teacher


def main(root):
    cells,atac,present,genes=load();x=cells.mean(2);a=atac.mean(1);n=len(x)
    delta=x[:,1]-x[:,0];late=x[:,2]-x[:,1]
    saved={};allres={}; rows=[];folds=[]
    for i in range(n):
        tr=np.flatnonzero(np.arange(n)!=i)
        with np.load(root/"initial"/f"weights-{i}.npz") as b:
            basis=b["basis"]
        q,absent,m,index,_,_=teacher(cells,atac,present,tr)
        j=basis[index]
        h=(ridge([x[:,0],a],delta,tr,[x[[i],0],a[[i]]])[0]-m)@basis
        ry=(delta[i]-m)[index]
        def next_step(mid):
            # Preserve the training reference exactly, then transport deviation from it.
            em=x[tr,2].mean(0);mm=x[tr,1].mean(0)
            dev=mid-mm
            pred=ridge([x[:,1]],x[:,2]-x[tr,2].mean(0),tr,[mid.reshape(1,-1)])[0]
            return em + basis@(basis.T@pred)
        updates={"anchored":h,"anchored_skip":np.zeros_like(h),
                 "anchored_cone":adjust(h,j,(q[i]-m)[index],"cone"),
                 "anchored_no_atac":adjust(h,j,(absent[i]-m)[index],"cone"),
                 "anchored_ray":adjust(h,j,(q[i]-m)[index],"ray")}
        for name,step in updates.items():
            innovation=basis@step
            mid=x[i,0]+m+innovation
            end=next_step(mid)
            saved.setdefault(name,[]).append([mid,end])
            allres.setdefault(name,[]).append(innovation)
        with np.load(root/"initial"/"pred.npz") as pred:
            expected=pred["cone"][i,0]-x[i,0]-m
        rows.append(dict(signed_raw=float((np.sign(q[i,index])==np.sign(delta[i,index])).mean()),
                     signed_residual=float((np.sign((q[i]-m)[index])==np.sign(ry)).mean()),
                     signed_residual_no_atac=float((np.sign((absent[i]-m)[index])==np.sign(ry)).mean()),
                     q_effect=float(np.sqrt(np.mean((q[i]-absent[i])**2))),
                     proxy_vs_secondary=cosine(q[i,index],m[index]),
                     cosine_common=cosine(m[index],delta[i,index]),
                     cosine_residual=cosine((q[i]-m)[index],ry)))
        folds.append((tr,basis,m,expected))
    # Swap an actual held-out peer's innovation in observed RNA, keeping the recipient origin,
    # common trajectory, and trained second step. No held midpoint or endpoint is routed.
    total=[]
    for i,(tr,basis,m,own) in enumerate(folds):
        def future(r):
            mid=x[i,0]+m+r
            diff=ridge([x[:,1]],late,tr,[mid[None]])[0]
            return mid+basis@(basis.T@diff)
        with np.load(root/"initial"/"pred.npz") as pred:
            np.testing.assert_allclose(future(own),pred["cone"][i,1],atol=1e-10)
        errors=[np.mean((future(folds[j][3])-x[i,2])**2) for j in tr]
        total.append(float(np.sqrt(np.mean(errors))))
    truth=x[:,1:]; scores={}
    for name,v in saved.items():
        by=np.sqrt(np.mean((np.array(v)-truth)**2,axis=-1))
        scores[name]={"per_donor":by.tolist(),"24h":float(by[:,0].mean()),"120h":float(by[:,1].mean())}
    np.savez_compressed(root/"conditional-pred.npz",**{k:np.array(v) for k,v in saved.items()},truth=truth)
    (root/"conditional.json").write_text(json.dumps(dict(folds=rows,scores=scores,
                   exact_swap_120h_by_donor=total,exact_swap_120h=float(np.mean(total))),indent=2))


if __name__=="__main__": main(Path(sys.argv[1]))
