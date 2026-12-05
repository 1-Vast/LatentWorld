"""Describe how often the frozen readout actually helped after departing from the shared choice."""
import json
import numpy as np
from experiment import HOME, dump
from readout import regret,tie_mask,by_origin


def run():
    out={}
    for tag in ["CHLA9_low","CHLA9_high","CHLA9_all","MG633","Dalin"]:
        z=np.load(HOME/"predictions"/(tag+".npz")); g,t=z["ids"],z["stages"]; own=z["own"];base=z["shared"]
        def avg(v):return float(by_origin(v,g,t).mean())
        v0=regret(z["y"],base); v1=regret(z["y"],own)
        changed=(tie_mask(own)!=tie_mask(base)).any(1)
        target=z["y"]-base;move=own-base
        target-=target.mean(1,keepdims=True);move-=move.mean(1,keepdims=True)
        num=(target*move).sum(1);den=np.linalg.norm(target,axis=1)*np.linalg.norm(move,axis=1)
        out[tag]=dict(weighted_changed=avg(changed),weighted_improved=avg(v1<v0-1e-10),weighted_worsened=avg(v1>v0+1e-10),
                      fold_rows=len(g),changed_rows=int(sum(changed)),improved_rows=int(sum(v1<v0-1e-10)),worsened_rows=int(sum(v1>v0+1e-10)),
                      centered_delta_cosine=avg(np.divide(num,den,out=np.zeros_like(num),where=den>1e-12)),
                      median_row_correction_to_remainder=float(np.median(np.linalg.norm(move,axis=1)/np.maximum(np.linalg.norm(target,axis=1),1e-10))),
                      regret_gap_by_lineage=dict(zip(np.unique(g).astype(str),by_origin(v1-v0,g,t))))
    dump("choice_audit.json",out)

if __name__=="__main__":run()
