"""Forecast a new C2C12 source from baseline samples, then separately reveal the endpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata


ROOT=Path(__file__).resolve().parent
MODEL=ROOT/"external-model.npz"
OUTPUTS=("open","direct","ridge","original","pdf_endpoint","skip")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(path):
    with np.load(path,allow_pickle=False) as data:
        return dict(data)


def mean_profile(data,genes,background):
    names=data["genes"].astype(str)
    index={s:i for i,s in enumerate(names)}
    ids=data["sample_ids"].astype(str)
    val=data["expression"].astype(float)
    if len(index)!=len(names) or val.shape!=(len(ids),len(names)):
        raise ValueError("Expected unique gene symbols and sample-by-gene expression")
    if not len(ids) or not all(ids) or len(set(ids))!=len(ids):
        raise ValueError("Expected unique nonempty sample IDs")
    missing=sorted(set(background)-set(names))
    if missing:
        raise ValueError("Measurement is missing locked background genes: "+", ".join(missing[:25]))
    bg={s:i for i,s in enumerate(background)}
    missing=sorted(set(genes)-set(bg))
    if missing:
        raise ValueError("Required frozen scoring genes missing: "+", ".join(missing))
    values=val[:,[index[s] for s in background]]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite values in selected measurement background")
    # Original C2C12 panel stores empirical rank percentiles in float32 before z-scoring.
    ranks=((rankdata(values,axis=1,method="average")-.5)/len(background)).astype(np.float32)
    selected=ranks[:,[bg[s] for s in genes]].astype(float)
    spread=selected.std(1,keepdims=True)
    if np.any(spread==0):
        raise ValueError("Constant 64-gene sample")
    return ((selected-selected.mean(1,keepdims=True))/spread).mean(0)


def forecast(x,m):
    ref=m["ref"]
    if ref.shape!=(3,64):
        raise ValueError("Expected single-origin 0/24/48-hour reference")
    a=x-ref[0]
    oldmid=a+(a @ m["prior_first"]) @ m["axes"].T
    original=ref[2]+oldmid+(oldmid @ m["prior_second"]) @ m["axes"].T
    newmid=a @ m["open_first"][0]
    return dict(middle=ref[1]+newmid,open=ref[2]+newmid @ m["open_second"][0],
                direct=ref[2]+a @ (m["direct_first"][0]+m["direct_second"][0]),
                ridge=ref[2]+a @ m["ridge"],original=original,
                pdf_endpoint=original+(m["keep"]-1)*(a-(a @ m["axes"]) @ m["axes"].T),
                skip=ref[2]+a @ m["open_second"][0])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="phase",required=True)
    predict=sub.add_parser("predict")
    predict.add_argument("--source",required=True)
    predict.add_argument("--universe",type=Path)
    evaluate=sub.add_parser("score")
    evaluate.add_argument("--forecast",type=Path,required=True)
    for cmd in (predict,evaluate):
        cmd.add_argument("--input",type=Path,required=True)
        cmd.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    dat=load(args.input)
    if args.phase=="predict":
        if args.out.exists() or args.out.suffix!=".npz":
            raise ValueError("Require a fresh forecast .npz output path")
        model=load(MODEL)
        labels=set(dat["genes"].astype(str))
        if args.universe:
            labels&=set(args.universe.read_text(encoding="utf-8-sig").splitlines())
        background=np.array([g for g in model["background"] if g in labels])
        x=mean_profile(dat,model["genes"],background)
        np.savez_compressed(args.out,**forecast(x,model),x0=x,source=args.source,
                            sample_ids=dat["sample_ids"],background=background,genes=model["genes"],
                            expected_background=len(model["background"]),code=digest(Path(__file__)),
                            weights=digest(MODEL),origin_sha256=digest(args.input))
        args.out.with_suffix(".sha256").write_text(digest(args.out)+"\n",encoding="utf-8")
    else:
        sidecar=args.forecast.with_suffix(".sha256")
        if sidecar.read_text(encoding="utf-8").strip()!=digest(args.forecast):
            raise ValueError("Forecast SHA-256 mismatch")
        pred=load(args.forecast)
        if str(pred["code"])!=digest(Path(__file__)) or str(pred["weights"])!=digest(MODEL):
            raise ValueError("Forecast source implementation or weights differ")
        if set(pred["sample_ids"].astype(str))&set(dat["sample_ids"].astype(str)):
            raise ValueError("Origin and endpoint sample IDs overlap")
        y=mean_profile(dat,pred["genes"],pred["background"])
        squared={k:float(np.mean((pred[k]-y)**2)) for k in OUTPUTS}
        out=dict(source=str(pred["source"]),genes=pred["genes"].tolist(),n_background=len(pred["background"]),
                 full_background=int(pred["expected_background"]),origin_ids=pred["sample_ids"].tolist(),
                 terminal_ids=dat["sample_ids"].tolist(),forecast_sha256=digest(args.forecast),
                 endpoint_sha256=digest(args.input),mse=squared,
                 rmse={k:v**.5 for k,v in squared.items()})
        args.out.write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
