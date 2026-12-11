"""Test the same roll-in intervention on RNA, with an external frozen atlas basis."""

import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar


DAYS = (0,1,3,5,7,9)


def atlas_representation(archive, atlas):
    with np.load(archive,allow_pickle=False) as a, np.load(atlas,allow_pickle=False) as g:
        catalog = g["genes"]
        shared = {x:i for i,x in enumerate(a["genes"])}
        enc = catalog[g["encoder_cols"]]
        kept = [i for i,x in enumerate(enc) if x in shared]
        dec = [x for x in catalog[g["score_cols"]] if x in shared]
        xidx = [shared[enc[i]] for i in kept]
        yidx = [shared[x] for x in dec]
        cov = g["cov"][np.ix_(kept,kept)]
        vals, axes = np.linalg.eigh(cov)
        basis = axes[:, -8:][:,::-1] / np.sqrt(vals[-8:][::-1])
        index = [list(a["times"]).index(24*d) for d in DAYS]
        x = a["data"][:,index][:,:,xidx]
        y = a["data"][:,index][:,:,yidx]
        assert len(yidx)>=80 and not set(xidx).intersection(yidx)
        assert np.isfinite(x).all() and np.isfinite(y).all()
        np.testing.assert_array_equal(a["ids"],a["don"])
        return a["don"],x@basis,y,basis,enc[kept],np.array(dec)


def learn_rates(z,objective,rollin):
    x0,x1,x3,x5 = np.moveaxis(z[:,:4],1,0)

    def cost(k,j):
        starts = np.stack([x0[:,j],x1[:,j]])
        ends = np.stack([x1[:,j],x3[:,j]])
        durations = np.array([[1.],[2.]])
        if objective == "fm":
            # Straight-path continuous velocity matching, scaled to compare integrated errors.
            mid=(starts+ends)/2
            prefix=np.mean((ends-starts+durations*k*mid)**2+(durations*k*(ends-starts))**2/12)
        else:
            prefix=np.mean((starts*np.exp(-durations*k)-ends)**2)
        post_obs=(x3[:,j]*np.exp(-2*k)-x5[:,j])**2
        post_roll=(x1[:,j]*np.exp(-4*k)-x5[:,j])**2
        return prefix+np.mean((1-rollin)*post_obs+rollin*post_roll)+.0001*k**2

    out=[]
    for j in range(z.shape[-1]):
        res=minimize_scalar(lambda k:cost(k,j),bounds=(0,1),method="bounded",options={"xatol":1e-13})
        assert res.success
        candidates=(0.,1.,res.x)
        out.append(min(candidates,key=lambda k:cost(k,j)))
    return np.array(out)


def run(panel,atlas,out):
    out.mkdir(exist_ok=True,parents=True)
    donors,x,y,basis,enc_score,readout_genes=atlas_representation(panel,atlas)
    tall = []
    for j, donor in enumerate(donors):
        ids=np.arange(len(donors))!=j
        # No D7/D9 source or held outcomes enter stage references, scaling, or readers.
        u=x[ids,:4]
        v=y[ids,:4]
        mean_x=u.mean(0)
        mean_y=v.mean(0)
        xc=u-mean_x
        yc=v-mean_y
        scale=np.maximum(xc.std(axis=(0,1)),.03)
        source=xc/scale
        reader_x=source.reshape(-1,source.shape[-1])
        reader_y=yc.reshape(-1,yc.shape[-1])
        readout=np.linalg.solve(reader_x.T@reader_x+.2*np.eye(reader_x.shape[1]),
                                reader_x.T@reader_y)
        stage = np.stack([mean_y[-1]+(mean_y[-1]-mean_y[-2])*t/2 for t in (2,4)])
        origin,cut=(x[j,i]-mean_x[i] for i in (1,2))
        origin,cut=origin/scale,cut/scale
        truth=y[j,4:]
        arrays=dict(genes=readout_genes,encode_genes=enc_score,basis=basis,cut=cut,
                    origin=origin,readout=readout,stage=stage,actual=truth)
        # A full early scoring-panel identity bypass exists only in this comparator.
        identity=stage+(y[j,1]-mean_y[1])
        predictions={"full_scoring_identity":identity,
                     "stage_only":stage}
        # Same encoded early input, time-extrapolated output after independent ridge fits.
        xx=source[:,1]
        coef=np.linalg.solve(xx.T@xx+.2*np.eye(xx.shape[1]),xx.T@yc[:,2:].reshape(len(xx),-1))
        yy=(origin@coef).reshape(2,-1)
        predictions["same_input_direct"]=stage+np.stack([yy[1]+k*(yy[1]-yy[0]) for k in (1,2)])
        for objective in ("endpoint","fm"):
            for variant,weight in (("observed_context",0.),("joint",.5)):
                rate=learn_rates(source,objective,weight)
                key=objective+"_"+variant
                u=origin*np.exp(-2*rate)
                arrays[key+"_rate"]=rate
                arrays[key+"_cache"]=u
                wrong=source[0,1]
                for mode,z in (("open",u),("skip",origin),("observed",cut),
                               ("wrong_origin",wrong*np.exp(-2*rate))):
                    propagated=np.exp(-np.array([[4],[6]])*rate)*z
                    predictions[key+"_"+mode]=stage+propagated@readout
        for name,value in predictions.items():
            arrays[name+"_prediction"]=value
            tall.append(dict(donor=donor,model=name,D7_mse=np.mean((value[0]-truth[0])**2),
                             D9_mse=np.mean((value[1]-truth[1])**2)))
        np.savez_compressed(out/f"RNA_{j:02}.npz",**arrays)
    # Remove the phase-mean prediction error across the 19 held donors only in this score.
    centered={}
    for path in sorted(out.glob("RNA_*.npz")):
        with np.load(path) as p:
            for name in p.files:
                if name.endswith("_prediction"):
                    centered.setdefault(name.removesuffix("_prediction"),[]).append(p[name]-p["actual"])
    for t in tall:
        j=list(donors).index(t["donor"])
        e=np.stack(centered[t["model"]])
        delta=e[j]-e.mean(0)
        t["D7_centered_mse"],t["D9_centered_mse"]=np.mean(delta**2,axis=1)
    with (out/"RNA_RESULTS.csv").open("w",newline="") as handle:
        writer=csv.DictWriter(handle,fieldnames=list(tall[0]))
        writer.writeheader()
        writer.writerows(tall)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("panel","atlas","output"):
        parser.add_argument(name,type=Path)
    p=parser.parse_args()
    run(p.panel,p.atlas,p.output)
