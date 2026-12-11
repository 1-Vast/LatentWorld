"""Recompute raw endpoints, check every score, and refit with each test future destroyed."""
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import load_npz

from experiment import DONORS,ROOT,load,run


def verify(root):
    truth=[]; diff=[];poison=[];reset=[]
    pred=dict(np.load(root/"initial"/"pred.npz")); report=json.loads((root/"initial"/"result.json").read_text())
    for d in DONORS:
        ds=[]
        for t in (3,7):
            m=np.load(ROOT/f"{d}-{t}-meta.npz"); idx=[np.where(m["gene"]==g)[0].item() for g in pred["genes"]]
            raw=load_npz(ROOT/f"{d}-{t}-rna.npz")[:,idx].astype(float)
            ds.append(np.asarray(raw.mean(axis=0)).ravel())
        truth.append(ds)
    truth=np.array(truth); raw_delta=float(np.max(np.abs(truth-pred["truth"])))
    for name,s in report["scores"].items():
        mse=(pred[name]-truth)**2
        per=np.linalg.norm(mse**.5,axis=-1)/np.sqrt(mse.shape[-1])
        diff.extend(abs(per[:,0]-s["24h_per_donor"]))
        diff.extend(abs(per[:,1]-s["120h_per_donor"]))
    data=load()
    for i in range(len(truth)):
        cells=data[0].copy(); cells[i,1:]=cells[i,1:,::-1,::-1]+10
        # origin remains unchanged; other donors' full data are unchanged
        with TemporaryDirectory(dir=root) as t:
            run((cells,*data[1:]),Path(t))
            replay=np.load(Path(t)/"pred.npz")
            for name in report["scores"]:
                change=float(np.max(np.abs(replay[name][i]-pred[name][i])))
                (reset if name=="measured_restart" else poison).append(change)
    assert raw_delta<1e-7 and max(diff)<1e-7 and max(poison)<1e-10 and min(reset)>1.
    (root/"verification.json").write_text(json.dumps(dict(source_points=truth.size,raw_max=raw_delta,
                 checked_source_scores=len(diff),scores_max=float(max(diff)),open_test_future_poison_max=max(poison),
                 restart_test_future_poison_min=min(reset)),indent=2))


if __name__=="__main__":verify(Path(sys.argv[1]))
