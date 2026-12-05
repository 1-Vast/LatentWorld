"""Test held-endpoint replacement, independently recompute metrics, and check technical-depth sensitivity."""
from pathlib import Path
from collections import defaultdict
import json
import sys
import numpy as np
from scipy.spatial.distance import jensenshannon
import model


def verify(prefix, datafile):
    arrays=np.load(prefix+"-predictions.npz")
    ctl=np.load(datafile)["reads"]
    summary=json.loads(Path(prefix+"-scores.json").read_text())
    discrepancy=0.;label_change=0.;num=0;losscnt=0
    rng=np.random.default_rng(929)
    for hold in range(2):
        stage="baseline/complete/"+("first" if hold==0 else "second")
        for g in range(3):
            target=[k for k in range(8) if model.KEYS[k][hold]==g]
            mutation=ctl.copy()
            for k in target:
                mutation[4+k]=rng.permutation(ctl[4+k])+2
            _,f=model.run(mutation,"baseline",False,hold,one_group=g)
            actual=defaultdict(list)
            for key,value in f.items():
                if key.endswith("/truth"):continue
                old=arrays[stage+"/"+key]
                label_change=max(label_change,float(abs(value-old).max()))
                num+=1
                k=key.split("/")[1]
                truth=arrays[f"{stage}/{g}/{k}/truth"].astype(float)
                val=old.astype(float)
                tag=key.split("/")[-1]
                measure=np.array([jensenshannon(truth,val)**2,.5*np.sum(abs(truth-val))])
                actual["swap" if tag.startswith("swap ") else tag].append(measure)
            for tag,m in actual.items():
                check=summary[stage]["three_folds"][g]["results"][tag]
                discrepancy=max(discrepancy,float(abs(np.mean(m,axis=0)-[check["JSD"],check["TV"]]).max()))
                losscnt+=2
    assert label_change==0 and discrepancy<2e-7
    return {"future_endpoint_replacement_arrays":num,"max_forecast_change":label_change,
            "independent_metrics":losscnt,"max_recompute_delta":discrepancy}


if __name__=="__main__":
    out=verify(sys.argv[1],sys.argv[2]);Path(sys.argv[3]).write_text(json.dumps(out,indent=2))
