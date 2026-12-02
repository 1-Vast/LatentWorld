"""Rebuild held endpoints from the input archives and score every saved forecast family."""
import hashlib
import json
from pathlib import Path
import platform
import socket
import sys
import numpy as np
import scipy
from panels import SOURCE,panels
from time_adapter import TimeAdapter, fit_clock, forecast

ROOT=Path(__file__).resolve().parent
PRED=ROOT/"predictions"


def read(name):
    return json.loads((ROOT/(name+".json")).read_bytes())


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):h.update(b)
    return h.hexdigest()


def main():
    full,extra,sensitivity,elapsed=[read(k) for k in ("results","challenges","followup","elapsed")]
    numbers=[];replays=[];sources=[]
    check=lambda a,b:np.testing.assert_allclose(a,b,atol=1e-9,rtol=0)
    def score(x,y,g,expect):
        e=np.linalg.norm(x.astype(float)-y.astype(float),axis=-1)/np.sqrt(y.shape[-1])
        err=abs(float(np.mean([np.mean(e[g==u]) for u in np.unique(g)]))-expect)
        assert err<1e-6,err
        numbers.append(err)
    all_panels={p.key:p for p in panels()}
    for name,p in all_panels.items():
        for mode,s in full["metrics"][name].items():
            key=name+"_"+mode
            with np.load(PRED/(key+".npz")) as f:
                ij=f["pairs"];y=p.test[:,ij[:,1]].astype(float);check(f["truth"],y)
                for k,v in s["scores"].items():score(f[k],y,p.group,v)
                for kind in s["posterior"]:
                    m=TimeAdapter.load(ROOT/"weights"/(key+"_"+kind+".npz"))
                    i,j=ij[0]
                    a=m.advance(m.start(p.test[:,i]),p.times[j]-p.times[i],"day").mean()
                    replays.append(float(abs(a-f[kind+"_rna"][:,0]).max()))
        with np.load(PRED/(name+"_relative.npz")) as f:
            ij=f["pairs"];y=p.test[:,ij[:,1]];check(y,f["truth"])
            score(f["ordinal"],y,p.group,full["relative"][name]["ordinal_forecast"])
            check(f["raw"]+f["mirror"],1)
        with np.load(PRED/(name+"_warp.npz")) as f:
            y=p.test[:,1:-1];check(y,f["truth"])
            for k,v in extra["warp"][name]["scores"].items():score(f[k],y,p.group,v)
        with np.load(PRED/(name+"_elapsed.npz")) as f:
            y=p.test[:,f["pairs"][:,1]];check(y,f["truth"])
            for k,v in elapsed[name]["scores"].items():score(f[k],y,p.group,v)
        with np.load(PRED/(name+"_ends.npz")) as z:
            truth=p.test[:,z["pairs"][:,1]]
            for k,v in sensitivity[name]["null"]["individual"].items():
                with np.load(PRED/(name+"_null"+k+".npz")) as f:
                    score(f["prediction"],truth,p.group,v)
        rec=sensitivity[name]["intervals"]
        if rec["available"]:
            with np.load(PRED/(name+"_intervals.npz")) as f:
                check(f["time"],p.times)
                for k,prefix in (("conformal",""),("raw","raw")):
                    hits=(f[prefix+"lo"]<=p.times+1e-9)&(f[prefix+"hi"]>=p.times-1e-9)
                    check(np.mean([np.all(hits[p.group==u]) for u in np.unique(p.group)]),rec[k]["group_joint"])
    for key,s in extra["cross"].items():
        target=all_panels[key.split("_to_")[1]]
        with np.load(PRED/(key+".npz")) as f:
            y=target.test[:,f["pairs"][:,1]];check(y,f["truth"])
            for k,v in s.items():score(f[k],y,target.group,v)
    h=np.load(SOURCE/"development-panels.npz")
    for n,s in extra["native"].items():
        idx=h[n+"_split"]=="test"
        with np.load(PRED/(n+"_native.npz")) as f:
            ij=f["pairs"];g=h[n+"_group"][idx];y=h[n+"_x"][idx][:,ij[:,1]]
            check(y,f["truth"])
            expected=np.stack([h[f"{n}_native_{i}_{j}"][idx] for i,j in ij],1)
            replays.append(float(abs(f["known"]-expected).max()))
            for k,v in s["scores"].items():score(f[k],y,g,v)
            amb=f["counts"]>1
            for k,v in s["ambiguous"].items():score(f[k][:,amb],y[:,amb],g,v)
            for unit,row in s["by_group"].items():
                take=g==unit
                for k,v in row.items():score(f[k][take],y[take],g[take],v)
    assert max(replays)<2e-6
    # Exercise the same public entry point across distinct information regimes.
    demo=all_panels["cuomo"]
    held=demo.test[:,0]
    anchored=TimeAdapter.load(ROOT/"weights/cuomo_full_anchors.npz")
    day=forecast(anchored,held,1,"day")
    check(day["future"],forecast(anchored,held,24,"hour")["future"])
    follow=anchored.advance(day["next_belief"],1,"day")
    check(follow.mean(),forecast(anchored,held,2,"day")["future"])
    stage=TimeAdapter.load(ROOT/"weights/cuomo_ordinal.npz")
    assert forecast(stage,held,1,"day")["future"] is None
    assert forecast(stage,held,1,"stage")["future"].shape==held.shape
    a,b=demo.fit[:,0],demo.fit[:,1]
    only=fit_clock(a,elapsed_pairs=(a,b,np.ones(len(a))))
    check(forecast(only,held,24,"hour")["future"],only.advance(held,1,"day"))
    phase=fit_clock(a)
    assert forecast(phase,held,24,"hour")["future"] is None
    artifacts=[]
    for folder in ("weights","predictions"):
        for path in sorted((ROOT/folder).glob("*")):
            artifacts.append(dict(path=str(path.relative_to(ROOT)),bytes=path.stat().st_size,sha256=sha(path)))
    for path in [*(SOURCE/(s+".npz") for s in ("cuomo","jerber","wot","larry","multiome","development-panels")),
                 Path("/root/autodl-tmp/lcw_joint_20261202/state/bmmc_panel.npz"),ROOT/"inputs/pancreas.h5ad"]:
        sources.append(dict(path=str(path),sha256=sha(path)))
    import h5py
    from pancreas import ordered
    with h5py.File(ROOT/"inputs/pancreas.h5ad") as raw,np.load(PRED/"pancreas.npz") as z:
        obs=raw["obs"][:];ids=obs["index"].astype(str)
        lookup=dict(zip(ids,range(len(ids))))
        labels=raw["uns/clusters_categories"].asstr()[:][obs["clusters"]]
        np.testing.assert_array_equal(labels[[lookup[s] for s in z["barcode"]]],z["label"])
        for name,expected in read("pancreas")["results"].items():assert ordered(z[name],z["label"])==expected
    (ROOT/"inventory.json").write_text(json.dumps(dict(root=str(ROOT),inputs=sources,artifacts=artifacts),indent=2))
    receipt=dict(host=socket.gethostname(),python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
        forecast_checks=len(numbers),score_max_error=max(numbers),prediction_replays=len(replays),replay_max_error=max(replays),
        weights=sum(v["path"].startswith("weights/") for v in artifacts),
        forecasts=sum(v["path"].startswith("predictions/") for v in artifacts),
        total_bytes=sum(v["bytes"] for v in artifacts),code={f.name:sha(f) for f in ROOT.glob("*.py")})
    (ROOT/"verification.json").write_text(json.dumps(receipt,indent=2))
    print(receipt)


if __name__=="__main__":main()
