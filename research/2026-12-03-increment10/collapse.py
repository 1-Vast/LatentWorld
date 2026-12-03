"""Check the exact one-call equivalent of the stage-conditioned two-step affine forecast."""
import argparse
import json
from pathlib import Path
import numpy as np

def collapse(model):
    basis=model["axes"]; rows=[]
    for s in range(len(model["reference"])-2):
        # Residuals are row vectors; both affine updates emit changes on the same output axes.
        u=model["first"][s];v=model["second"][s+1]
        rows.append(u+v+(u@basis.T)@v)
    return np.asarray(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs",type=Path);ap.add_argument("out",type=Path);args=ap.parse_args()
    records={}
    for path in sorted(args.runs.glob("*/*/open_model.npz")):
        with np.load(path) as model,np.load(path.parent/"test.npz") as q:
            ref,basis=model["reference"],model["axes"]
            matrices=collapse(model)
            # Clock from x0 only; the real starting stage and the real midpoint are both hidden.
            dist=((q["x0"][:,None]-model["clock_reference"][None,:-2])/model["clock_scale"])**2
            logits=-dist.mean(-1)/(2*model["temperature"])
            p=np.exp(logits-logits.max(1,keepdims=True));p/=p.sum(1,keepdims=True)
            res=q["x0"][:,None]-ref[:-2]
            mapped=res+np.einsum("nsg,sgk->nsk",res,matrices)@basis.T
            pred=np.einsum("ns,nsg->ng",p,ref[2:]+mapped)
            discrepancy=float(np.max(np.abs(pred-q["open"])))
            np.testing.assert_allclose(pred,q["open"],atol=3e-12,rtol=0)
            records[str(path.parent.relative_to(args.runs))]=dict(windows=len(p),axes=basis.shape[1],
                max_abs_error=discrepancy,
                mean_rmse=float(np.sqrt(np.mean((pred-q["y"])**2,axis=1)).mean()))
    args.out.write_text(json.dumps(records,indent=2)+"\n")
    print(len(records),"frozen models. Maximum difference",max(x["max_abs_error"] for x in records.values()))
if __name__=="__main__":
    main()
