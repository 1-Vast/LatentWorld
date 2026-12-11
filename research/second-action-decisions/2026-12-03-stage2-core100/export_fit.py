"""Refit all locked paths on full training panels and verify compact inference exports."""
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from first_leg import FirstLeg
from gate import refit
from panels import HISTORY, Panels
from response import Potential
from run100 import OUT, write
from stage2 import ResponseHead, compiled


def ensemble(f, paths):
    models = [refit(f, p["rounds"]) for p in paths]
    merged = Potential(f)
    merged.factor = np.mean([m.factor for m in models])
    blocks = {}
    for m in models:
        for kind, coef in m.blocks:
            blocks.setdefault(kind, np.zeros_like(coef))
            blocks[kind] += coef*m.factor/(len(models)*merged.factor)
    merged.blocks = list(blocks.items())
    for shared in (False, True):
        args=f.a,f.s[f.g],f.z[f.g]
        expected=np.mean([m.predict(*args, shared=shared) for m in models],0)
        assert np.allclose(expected,merged.predict(*args, shared=shared),atol=1e-11,rtol=0)
    return merged


def main():
    data=Panels()
    locks=json.loads((OUT/"lock.json").read_text())
    dest=OUT/"deploy"
    dest.mkdir(exist_ok=True)
    entries={}
    for panel in ("lung","iris"):
        f=data.fold(panel,[])
        fit=ensemble(f,[p for p in locks if p["panel"]==panel])
        first=FirstLeg.fit(f,data)
        actions=[f"{d} | {v:g}" for d,v in data.actions] if panel=="lung" else ["TgfB","BMP","Wnt","RA","Fgf","Shh"]
        genes=np.load(HISTORY/"iris_condition_counts.npz",allow_pickle=False)["genes"][f.encoder["genes"]].astype(str).tolist() if panel=="iris" else []
        for name in ("common","experimental_state","mean") if panel=="iris" else ("common","experimental_state"):
            if name=="mean":
                fit.base[1:]=0
                fit.blocks=[]
            head=compiled(f,fit,actions,shared=name=="common")
            path=dest/f"{panel}_{name}.pt"
            payload=dict(head=head.state_dict(), first_leg=first.state_dict(), panel=panel, feature_names=first.features,
                         action_names=actions, output_genes=genes, first_actions=["osimertinib_DTP"] if panel=="lung" else actions,
                         training_units=f.tr.tolist(), output="growth utility" if panel=="lung" else "log-normalized population RNA")
            torch.save(payload,path)
            chk=torch.load(path,map_location="cpu")
            loaded=ResponseHead.restore(chk["head"])
            args=[torch.tensor(v,dtype=torch.float64) for v in (f.s[f.g],f.z[f.g],f.a)]
            assert torch.equal(loaded(*args),head(*args))
            entries[path.name]=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), bytes=path.stat().st_size,
                                     training_units=len(f.tr),state_coordinates=f.z.shape[1], output_dim=len(head.endpoint))
    write("exports.json",entries)
    print(entries)


if __name__=="__main__":
    main()
