"""Assess the RNA passage ambiguity without pooling Early and Late as technical replicates."""
from copy import copy
from pathlib import Path
import json
import numpy as np
import pandas as pd
from data import busch,split
from experiment import OUT,assess,summarize,dump


def main():
    data=busch();tr,he=split(data)
    lock=json.loads((OUT/"lock.json").read_text())
    raw={};results={};meta={}
    for stage in ("Early","Late"):
        d=copy(data);d.reps=list(data.reps);d.delta=data.delta.copy()
        f=pd.read_csv("raw/primary_tpm.tsv",sep="\t",usecols=[0,1,2])
        for i,u in enumerate(d.ids):
            tab=f[f.cell_line==u]
            if len(tab):
                ix=np.flatnonzero(tab.replicate.str.startswith(stage))
                assert len(ix)>0
                d.reps[i]=data.reps[i][ix]
                d.delta[i]=d.reps[i].mean(0)
                meta.setdefault(stage,{})[u]=tab.iloc[ix].replicate.tolist()
        for name,y in (("primary",d.y),("dose_series",d.area)):
            result,_=assess(d,tr,he,y,y[tr].mean(0),lock,stage+name,raw)
            results[stage+name]=summarize(result)["mixed"]
    np.savez_compressed(OUT/"passage_predictions.npz",**raw)
    dump("passage.json",dict(results=results,passages=meta))
    print({k:{name:round(m["regret"],4) for name,m in row.items() if name in ("measured","predicted","matched_measured_swap")} for k,row in results.items()})

if __name__=="__main__":main()
