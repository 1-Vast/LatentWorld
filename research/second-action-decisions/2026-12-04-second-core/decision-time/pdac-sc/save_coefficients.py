"""Archive the fitted kernel coefficients and independently replay the frozen heads."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def run(data, matrix, outdir):
    sys.path.insert(0,str(data.resolve()))
    from sc_validate import MODES, feature_blocks, load_input
    from run import GRID, kernel
    from bliss_select import truncated

    rr=json.loads((outdir/"locked.json").read_text())
    dev=np.load(data/"sc-frozen-dev"/"development.npz")
    names,m,v,genes,_=load_input(matrix/"features.npz",dev["vocab"])
    tr=[names.index(p) for p in rr["development"]]
    te=[names.index(p) for p in rr["new_test"]]
    y=dev["y"][:,[dev["pats"].tolist().index(p) for p in rr["development"]]]
    prior=np.nanmean(y,axis=1)
    raw=y-prior[:,None]
    ranked=raw-np.nanmean(raw,axis=2,keepdims=True)
    stack=lambda x:np.nan_to_num(x.transpose(1,0,2,3)).reshape(len(tr),-1)
    label=np.concatenate((stack(raw),stack(ranked)),axis=1)
    target_mean=label.mean(0)
    arrays={"genes":np.array(genes),"development":rr["development"],"mean_train":m[tr],"sd_train":v[tr],
            "prior":prior,"target_mean":target_mean}
    reconstructed={}
    for ctx in ("mean","mean_dispersion"):
        aa,bb,wrong=feature_blocks(m[tr],v[tr],m[te],v[te],ctx)
        if wrong is not None:
            bb=np.concatenate((bb,wrong))
        arrays[ctx+"/training_inputs"]=aa
        for method in MODES:
            j=rr["hyperparameters"][ctx][method]
            key=ctx+"/"+method
            if j==6:
                pred=np.zeros((len(bb),label.shape[1]))
            else:
                kind,reg=GRID[j]
                kk,cc=kernel(aa,bb,kind)
                k=kk-kk.mean(0)[None,:]-kk.mean(1)[:,None]+kk.mean()
                c=cc-kk.mean(0)[None,:]-cc.mean(1)[:,None]+kk.mean()
                coef=np.linalg.solve(k+reg*np.eye(len(tr)),label-target_mean)
                arrays[key+"/coefficients"]=coef
                arrays[key+"/training_kernel_column_means"]=kk.mean(0)
                arrays[key+"/training_kernel_grand_mean"]=np.array(kk.mean())
                pred=target_mean+c@coef
            straight,within=pred.reshape(len(bb),2,2,10,5).transpose(1,0,2,3,4)+prior
            d=straight[:,1]-straight[:,0]
            if method=="rank1":
                delta=truncated(d,1)
            elif method=="additive":
                delta=d.mean(1,keepdims=True)+d.mean(2,keepdims=True)-d.mean((1,2),keepdims=True)
            if method=="direct": output=straight
            elif method=="direct_centered": output=within
            else:output=np.stack((straight[:,1]-delta,straight[:,0]+delta),axis=1)
            reconstructed[ctx+"_"+method]=output[:len(te)]
            if wrong is not None and method=="rank1":
                reconstructed["mean_dispersion_swapped"]=output[len(te):].reshape(len(te),len(tr),2,10,5).mean(1)
    reconstructed["common"]=np.repeat(prior[None],len(te),axis=0)
    delta=truncated(np.array([prior[1]-prior[0]]),1)[0]
    reconstructed["common_rank1"]=np.repeat(np.stack((prior[1]-delta,prior[0]+delta))[None],len(te),axis=0)
    obs=np.load(outdir/"locked.npz")
    assert set(reconstructed)==set(obs.files)-{"patients"}
    maxerr=max(float(abs(zz-obs[k]).max()) for k,zz in reconstructed.items())
    assert maxerr<1.e-11
    outfile=outdir/"coefficients.npz"
    np.savez_compressed(outfile,**arrays)
    rec={"n_arrays":len(arrays),"n_predictions":sum(z.size for z in reconstructed.values()),
         "max_abs":maxerr,"sha256":hashlib.sha256(outfile.read_bytes()).hexdigest()}
    (outdir/"coefficient-replay.json").write_text(json.dumps(rec,indent=2))
    print(rec)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for m in ("data","matrix","out"):
        parser.add_argument("--"+m,type=Path,required=True)
    args=parser.parse_args()
    run(args.data,args.matrix,args.out)
