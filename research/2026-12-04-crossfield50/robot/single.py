"""Lock on complete labeled clones, confirm from a single measured D4 arm on new clones."""
import json
import sys
from pathlib import Path

import numpy as np
from filter import LARRY, run_fold
import anchor
from verify import geometric_median


def run(output):
    output.mkdir(parents=True,exist_ok=True)
    d=np.load(LARRY); ok=d["count"]>0
    dev=np.flatnonzero(ok.all(1)); unit_ids=[]; truth=[];predictions={}; details={}
    for arm in [1,2]:
        new=np.flatnonzero(ok[:,3:].all(1)&ok[:,arm]&~ok[:,3-arm])
        ids=np.r_[dev,new]; w=d["target"][ids]; units=d["ids"][ids]
        train_fold=d["fold"][dev]
        te=np.arange(len(dev),len(ids))
        splits=[(np.flatnonzero(train_fold!=f),np.flatnonzero(train_fold==f),te)
                for f in range(5)]
        data=w[:,0],w[:,arm],w[:,3]-w[:,4],units,units,splits
        methods={}; swp=[]; selections=[]
        for fold in range(5):
            pri=run_fold("larry",data,fold)[0]
            out,sw,state,sel=anchor.run("larry",data,fold)
            # Same test identities in the same order for every fitted split.
            for n in ("filter","anchor","observed_direct","residual","lowrank","shuffle"):
                methods.setdefault(n,[]).append(out[n])
            for n in ("joint_direct","mid_direct","history_direct","common"):
                methods.setdefault(n,[]).append(pri[n])
            swp.append(sw["values"])
            selections.append(sel)
            np.savez_compressed(output/f"arm{arm}-fold{fold}-state.npz",**state)
        ensemble={n:np.mean(v,axis=0) for n,v in methods.items()}
        median=geometric_median(data[2][:len(dev)],np.ones(len(dev))/len(dev))
        ensemble["geometric_median"]=np.tile(median,(len(new),1))
        actual=data[2][te];swaps=np.mean(swp,axis=0)
        loc=sw["index"]
        errors={n:np.sqrt(((p-actual)**2).mean(1)) for n,p in ensemble.items()}
        errors["swapped"]=np.array([np.sqrt(((swaps[loc==i]-v)**2).mean())
                                   for i,v in enumerate(actual)])
        details[str(arm)]=dict(n=len(new),scores={n:float(v.mean()) for n,v in errors.items()},
                               choices=selections)
        for n,e in errors.items():predictions.setdefault(n,[]).extend(e)
        np.savez_compressed(output/f"arm{arm}-predictions.npz",**ensemble,rows=new,
                            swap=swaps,swap_source=loc)
        unit_ids.extend(d["ids"][new].tolist());truth.extend(actual)
    assert len(unit_ids)==len(set(unit_ids))==15
    method="filter";rng=np.random.default_rng(719)
    details["all"]=dict(scores={},paired_differences={})
    for n,v in predictions.items():
        dif=np.array(predictions[method])-v
        details["all"]["scores"][n]=float(np.mean(v))
        details["all"]["paired_differences"][n]=dict(
            wins=int((dif<-1e-9).sum()),
            ci=np.quantile(rng.choice(dif,(20000,len(dif))).mean(1),[.025,.975]).tolist())
    (output/"result.json").write_text(json.dumps(details,indent=2))


if __name__=="__main__":
    run(Path(sys.argv[1]))
