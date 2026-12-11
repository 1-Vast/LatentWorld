"""Recompute scores from saved predictions, original measured futures and donor annotations."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parent
RESEARCH=Path(os.environ.get("LW_RESEARCH_ROOT",ROOT.parent))


def read(name):
    return json.loads((ROOT/name).read_bytes())


def rmse(x,y):
    return np.linalg.norm(x.astype(float)-y.astype(float),axis=-1)/np.sqrt(x.shape[-1])


def audit():
    changes=[]
    counts={}
    def check(got,want,kind):
        d=float(np.max(abs(np.asarray(got)-np.asarray(want))))
        changes.append(d)
        counts[kind]=counts.get(kind,0)+1
        assert d<1e-10,(kind,d)
    archive=np.load(ROOT/"development-panels.npz"); a=np.load(ROOT/"codec-pred.npz")
    sc=read("codec.json")
    prior=np.load(RESEARCH/"2026-12-02-core-integration/architecture/predictions.npz")
    historical=[]
    for n in ("Cuomo","Jerber"):
        with np.load(RESEARCH/"2026-12-02-staged-world/drug/development-input.npz") as original:
            raw=original[("cu_" if n=="Cuomo" else "je_")+"mean"][archive[n+"_rows"]]
        raw=(raw-raw.mean(-1,keepdims=True))/raw.std(-1,keepdims=True)
        assert np.max(np.abs(raw-archive[n+"_x"]))<3e-7
        held=archive[n+"_split"]=="test"
        for seed in (19,43):
            s=f"{n}_{seed}"
            pp=a[s+"_pairs"];g=a[s+"_group"];truth=raw[held].astype("f4")[:,pp[:,1]]
            np.testing.assert_array_equal(truth,a[s+"_truth"])
            one=np.diff(pp,axis=1).ravel()==1;free=pp[:,0]==0
            for k,metrics in sc["results"][s]["scores"].items():
                e=rmse(a[s+"_"+k],truth)
                by=np.stack([e[g==v].mean(0) for v in np.unique(g)])
                check((by[:,one].mean()+by[:,free].mean())/2,metrics["score"],"A")
            for mode,mask in (("one",one),("open",free)):
                historical.append(float(abs(a[s+"_R1"][:,mask]-prior[f"{n}_r10_{seed}_{mode}"]).max()))
            vals=sc["results"][s]["diagnostics"]
            check(vals["source_mse"]+vals["displacement_mse"]+vals["error_cross_term"],vals["endpoint_mse"],"A_identity")
        dc=np.load(ROOT/"direct-control-pred.npz")
        for k,v in read("direct_control.json")[n].items():
            e=rmse(dc[n+"_"+k],truth)
            e=np.stack([e[g==u].mean(0) for u in np.unique(g)])
            check((e[:,one].mean()+e[:,free].mean())/2,v["score"],"A_extra")
    assert max(historical)<3e-6
    b=np.load(ROOT/"branch-pred.npz");data=np.load(ROOT/"donors.npz")
    pos={str(p):i for i,p in enumerate(data["probe"])}
    dd={(u,v):i for i,(u,v) in enumerate(zip(data["donor"],data["action"]))}
    w=np.load(RESEARCH/"time-and-duration/2026-12-02-time-model/wot.npz")
    def wot(batch,cond,day):
        return w["x"][(w["batch"]==batch)&(w["condition"]==cond)&(w["days"]==day)][0]
    for tag,details in read("branch.json")["scores"].items():
        ds=b[tag+"_donor"]
        if tag=="wot":
            truth=np.stack([wot(u,"2i",s)-wot(u,"serum",s) for u,s in zip(ds,b[tag+"_day"])])
        else:
            probes=b[tag+"_probe"]
            p,q=("IL4","IL10") if tag.startswith("primary") else ("MP","AZM")
            truth=[]
            for i,u in enumerate(ds):
                ix=[pos[k] for k in (probes[i] if probes.ndim==2 else probes)]
                truth.append(data["x"][dd[u,p],ix].astype(float)-data["x"][dd[u,q],ix].astype(float))
            truth=np.stack(truth)
        np.testing.assert_array_equal(b[tag+"_truth"],truth)
        for k,v in details.items():check(rmse(b[tag+"_p_"+k],truth),v["rmse"],"B")
    c=np.load(ROOT/"increments-pred.npz"); inc=read("increments.json")
    jdata=np.load(RESEARCH/"2026-12-01-partial-observation/intervals/jerber_means.npz")
    fud=np.load(RESEARCH/"2026-12-02-unpaired-training/fly.npz")
    for tag,arms in inc.items():
        g=c[tag+"_group"]
        if tag in ("cuomo","jerber"):
            if tag=="cuomo":
                panel=np.load(RESEARCH/"2026-12-01-server-rollout/inputs/cuomo.npz")
                ids=(panel["split"]=="test")&(panel["cells"].min(1)>=10)
            else:
                panel=jdata
                ids=(panel["unit"]=="pool1")&(panel["counts"].min(1)>=10)
            ids &= np.isfinite(panel["mean"]).all((1,2))
            truth=panel["mean"][ids][:,c[tag+"_pairs"][:,1]]
        elif tag in ("Dox","2i","serum"):
            days=np.unique(w["days"][w["condition"]==tag])
            truth=np.stack([wot("C2",tag,days[j]) for i,j in c[tag+"_pairs"]])[None]
            fitted=np.unique(np.r_[np.arange(0,len(days),2),len(days)-1])
            assert not np.isin(c[tag+"_pairs"][:,0],fitted).any()
        elif tag.startswith("comp"):
            idx=archive["Jerber_rows"][archive["Jerber_split"]=="test"]
            truth=jdata["mean"][idx,int(tag[5])]
            if tag.endswith("pair"):
                i,j=c[tag[:-4]+"_near"].T
                truth=truth[i]-truth[j]
        else:
            truth=np.stack([[fud["x"][(fud["lib"]==lab)&(fud["age"]==fud["ages"][v])].mean(0)
                       for u,v in c["fly_pairs"]] for lab in ("exp3","exp10")])
            if tag=="fly_pair":truth=(truth[0]-truth[1])[None]
        np.testing.assert_allclose(truth,c[tag+"_truth"],atol=1e-10,rtol=0)
        for k,v in arms.items():
            e=rmse(c[tag+"_p_"+k],truth)
            check(np.mean([e[g==group].mean() for group in np.unique(g)]),v["macro"],"C")
    clone=np.load(ROOT/"larry.npz"); pred=np.load(ROOT/"clones-pred.npz")
    for tag,arms in read("clones.json")["results"].items():
        lookup=dict(zip(clone["clone"],range(len(clone["clone"]))))
        ix=[lookup[i] for i in pred[tag+"_clone"]]
        assert np.all(clone["split"][ix]=="test")
        truth=clone["x"][ix,3:5]
        np.testing.assert_array_equal(truth,pred[tag+"_truth"])
        for k,v in arms.items():
            p=pred[tag+"_p_"+k]
            check(rmse(p[:,0]-p[:,1],truth[:,0]-truth[:,1]),v["delta"],"B_clone")
            if v["end"] is not None:check(rmse(p,truth).mean(1),v["end"],"B_clone_endpoint")
    files=["PROTOCOL.md","CLONE-PROTOCOL.md","development-panels.npz","donors.npz","larry.npz",
           "codec.py","branch.py","increments.py","clones.py","direct_control.py"]
    receipts={k:hashlib.sha256((ROOT/k).read_bytes()).hexdigest() for k in files}
    return dict(score_checks=counts,max_score_error=max(changes),original_checkpoint_max_difference=max(historical),
                hashes=receipts)


if __name__=="__main__":
    receipt=audit()
    (ROOT/"verification.json").write_text(json.dumps(receipt,indent=2))
    print(receipt["score_checks"],receipt["max_score_error"])
