"""A direct stage-increment reference using only legally observed RNA."""
from pathlib import Path
import json

import numpy as np

from weekly_rollout import PATHS, source

panel=Path("/root/autodl-tmp/lcw_external_rna_memory_20261211/source/weekly.npz")
expr,genes,gsm,idx=source(panel)
lookup={g:i for i,g in enumerate(genes)}
folder=Path("runs/weekly")
summary={}
for setting in (3,4):
    records={"branch":{},"open_change":{},"restart_change":{},"end":{}}
    for hold in (1,2,3):
        with np.load(folder/f"hold{hold}_max{setting}.npz",allow_pickle=False) as f:
            legal=set(f["train_gsm"])
            # The same fixed RNA projection constrains the alternative.
            cols=[lookup[g] for g in f["genes"]]
            x=expr[:,cols]
            basis,center=f["basis"],f["anchor"]
            z=(x-center)@basis
            remaining=[r for r in (1,2,3) if r!=hold]
            candidates={0:{},1:{}}
            for path in PATHS:
                for i,(label,action) in enumerate(path,2):
                    prev="W1" if i==2 else path[i-3][0]
                    these=[z[idx[r,label]]-z[idx[r,prev]] for r in remaining
                           if (r,label) in idx and gsm[idx[r,label]] in legal]
                    if these:candidates[action].setdefault(i,[]).append(np.mean(these,axis=0))
            pred,actual=[],[]
            preds=np.zeros((2,2,len(cols)))
            assert gsm[idx[hold,"W1"]] not in legal
            for q,path in enumerate(PATHS):
                named_mid,named_end=path[-2][0],path[-1][0]
                last_action=path[-1][-1]
                domain=candidates[last_action]
                inc=np.mean(domain[max(domain)],axis=0)
                use=[idx[r,named_mid] for r in remaining]
                assert all(gsm[n] in legal for n in use)
                w1=[idx[r,"W1"] for r in remaining]
                initial=z[idx[hold,"W1"]]-z[w1].mean(0)
                mid=z[use].mean(0)+initial
                y=(mid+inc)@basis.T+center
                preds[q]=(mid@basis.T+center,y)
                if (hold,named_end) not in idx:continue
                true=x[idx[hold,named_end]]
                true_mid=x[idx[hold,named_mid]]
                def add(name,err):
                    records[name].setdefault(hold,[]).append(np.mean(err**2))
                add("end",y-true)
                add("open_change",inc@basis.T-(true-true_mid))
                add("restart_change",(z[idx[hold,named_mid]]+inc)@basis.T+center-true)
                pred.append(y);actual.append(true)
            if len(pred)==2:add("branch",(pred[0]-pred[1])-(actual[0]-actual[1]))
        np.savez_compressed(folder/f"increment_{hold}_{setting}.npz",pred=preds)
    summary[setting]={k:float(np.sqrt(np.mean([np.mean(v) for v in rows.values()]))) for k,rows in records.items()}
(folder/"increment.json").write_text(json.dumps(summary,indent=2)+"\n")
