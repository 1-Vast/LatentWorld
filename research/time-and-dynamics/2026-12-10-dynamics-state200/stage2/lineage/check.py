"""Independent scoring plus two rival predictors, using only development wells for selection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist
from run import cv_splits, data, direct, features, project, weights


def kernel(d,tr,te,branch,alpha,width):
    codes=np.unique(d["media"][tr])
    def features_for(ix):
        z=features(d,ix,0,d["obs"][ix,0],codes)
        z=np.c_[z,np.diff(d["time"][ix])[:,1]/4]
        return z if branch=="open" else np.c_[z,d["obs"][ix,1]]
    a,b=features_for(tr),features_for(te)
    w=weights(d["exp"][tr])
    s=np.maximum(np.sqrt(w@(a-w@a)**2),.08)
    g=np.exp(-cdist(a/s,a/s,"sqeuclidean")/(width*len(s)))
    k=np.exp(-cdist(b/s,a/s,"sqeuclidean")/(width*len(s)))
    y=d["obs"][tr,2]
    beta=np.linalg.solve(g+alpha*np.diag(1/w),y-w@y)
    return project(w@y+k@beta)


def main(path,folder):
    d=data(path)
    z=np.load(folder/"predictions_and_weights.npz")
    metrics=json.loads((folder/"summary.json").read_text())
    ids=z["test"];tr=z["train"];y=d["obs"][ids,2];atoms=d["obs"][tr,2]
    assert np.array_equal(y,z["truth"]) and np.array_equal(atoms,z["PBSatoms"])
    assert set(d["clone"][ids]).isdisjoint(d["clone"][tr])
    def rmse(p,t):
        return np.sqrt(np.square(p-t).mean(1)).mean()
    diffs=[]
    for k,v in metrics["FSRS"]["test"].items():
        if "FSRS"+k in z and z["FSRS"+k].shape==y.shape:
            diffs.append(abs(v-rmse(z["FSRS"+k],y)))
    for k,v in metrics["PBS"]["test"].items():
        if "PBS"+k not in z or not isinstance(v,dict):
            continue
        es,cr,point=[],[],[]
        for p,truth in zip(z["PBS"+k],y):
            assert abs(p.sum()-1)<1.e-12
            pair=p[:,None]*p[None,:]
            es.append(p@np.linalg.norm(atoms-truth,axis=1) - .5*np.sum(pair*np.linalg.norm(atoms[:,None]-atoms[None,:],axis=2)))
            cr.append(p@abs(atoms[:,7]-truth[7])-.5*np.sum(pair*abs(atoms[:,None,7]-atoms[None,:,7])))
            point.append(np.linalg.norm(np.average(atoms,axis=0,weights=p)-truth))
        diffs.extend(abs(v[k]-np.mean(values)) for k,values in (("energy",es),("crps",cr),("point_energy",point)))
    assert max(diffs)<1.e-12
    # Same 20 kernel settings, kept separate from the original direct selection.
    grid=[(a,w) for a in (.002,.01,.04,.12,.35) for w in (.25,.6,1.5,4.)]
    cv=[]
    for a,w in grid:
        vals=[];groups=[]
        for sub,val in cv_splits(d,tr):
            vv=[]
            for branch in ("open","updated"):
                pred=kernel(d,sub,val,branch,a,w)
                vv.append(np.sqrt(((pred-d["obs"][val,2])**2).mean(1)))
            vals.extend(np.mean(vv,axis=0))
            groups.extend(d["exp"][val])
        cv.append(weights(np.asarray(groups))@vals)
    chosen=grid[np.argmin(cv)]
    store={};extra={}
    for branch in ("open","updated"):
        pred=kernel(d,tr,ids,branch,*chosen)
        extra[branch+"_kernel"]=float(rmse(pred,y));store[branch+"_kernel"]=pred
        lo=z["FSRS"+branch]; cc=z["FSRScopy_"+branch]
        extra[branch+"_win_vs_copy"]=int((np.linalg.norm(lo-y,axis=1)<np.linalg.norm(cc-y,axis=1)).sum())
        # Keep the same conditional *mean*. Move the joint cloud of training endpoints around it,
        # leaving its residual variability unconditioned on the recipient's origin.
        p=z["PBS"+branch];joint_mean=p@atoms
        base=z["PBScommon"]
        centered=[]
        for i,w in enumerate(base):
            a=(atoms - w@atoms) + joint_mean[i]
            # Use a bounded simplex-valued forecast; projection can change the mean near a boundary.
            aa=project(a);centered.append(w@np.linalg.norm(aa-y[i],axis=1)-.5*w@cdist(aa,aa)@w)
        extra[branch+"_shift_project_score"]=float(np.mean(centered))
    np.savez_compressed(folder/"control_predictions.npz",**store)
    receipt=dict(score_checks=len(diffs),max_error=float(max(diffs)),kernel_choice=chosen,extra=extra,
         archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),train_experiments=sorted(set(d["exp"][tr])),
         test_experiments=sorted(set(d["exp"][ids])),test_wells=len(ids))
    (folder/"verification.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("path",type=Path);p.add_argument("folder",type=Path)
    a=p.parse_args();main(a.path,a.folder)
