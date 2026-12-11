"""Compare poisoned refits, reload the native checkpoint, and recompute scores."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import native as n


def check():
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    folders=sorted(p for p in Path("frozen").iterdir() if p.is_dir())
    max_p=0.
    total_arrays=0
    weights=0
    nll={}
    for f in folders:
        alt=Path("poisoned")/f.name
        with np.load(f/"pred.npz") as a,np.load(alt/"pred.npz") as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key],b[key])
                total_arrays+=1
            saved_p=a["p"]
            x0=a["ids"]
            n.fc.ROOT,h=n.metadata(f.name)
            cfg=json.loads((f/"config.json").read_text())
            x,y,s,ids,k=n.fc.load(f.name)
            tr=s!="test";te=~tr
            obs=y[te]; marg=obs.sum(2)
            np.testing.assert_array_equal(x0,ids[te])
            group=f.name.split("-fold")[0]
            tbl=nll.setdefault(group,{})
            for key in a.files:
                v=a[key]
                target=marg if key in ["p","pcommon","strongp"] else obs
                if v.shape==target.shape and key not in ["z","z0"]:
                    vals=[float(-np.dot(v0.ravel(),np.log(q.ravel().clip(1e-14)))) for v0,q in zip(target,v)]
                    tbl.setdefault(key,[]).extend(vals)
        p=torch.load(f/"native.pt",map_location="cpu",weights_only=True)
        p2=torch.load(alt/"native.pt",map_location="cpu",weights_only=True)
        for key,v in p["weights"].items():
            torch.testing.assert_close(v,p2["weights"][key],atol=0,rtol=0)
            weights+=1
        model=n.FateWorld(p["g"],p["k"]).to(n.CUDA).eval()
        model.load_state_dict(p["weights"],strict=True)
        xp=(torch.as_tensor(x[te])-p["xmean"])/p["xstd"]
        with torch.no_grad():
            pred=model(xp.to(n.CUDA),*h)[0].softmax(-1).double().cpu().numpy()
        c=y[tr].sum(2).mean(0)+.0001/len(k)
        c/=c.sum()
        restored=(1-cfg["shrink"])*pred+cfg["shrink"]*c
        max_p=max(max_p,float(np.max(np.abs(saved_p-restored))))
    report=json.loads(Path("frozen/scores.json").read_text())
    differences=[abs(np.mean(v)-report[grp]["scores"][key]["NLL"])
                 for grp,d in nll.items() for key,v in d.items()]
    assert len(folders)==11 and max_p<1e-6 and max(differences)<1e-10
    n.dump(Path("verification.json"),dict(n_outer_fits=len(folders),matched_prediction_arrays=total_arrays,
        matched_state_dict_tensors=weights,reloaded_maximum_marginal_discrepancy=max_p,
        independently_recomputed_NLL=len(differences),maximum_NLL_discrepancy=max(differences),
        same_after_replacing_test_targets=True,gpu=torch.cuda.get_device_name(0),
        source_hash=hashlib.sha256((n.HERE/"code/src/world/model.py").read_bytes()).hexdigest()))


if __name__=="__main__":
    check()
