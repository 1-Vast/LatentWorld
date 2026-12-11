"""Rescore archived errors/forecasts and compare server versus local fits."""
import itertools
import json
from pathlib import Path

import numpy as np


def diff(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return max((diff(v,b[k]) for k,v in a.items()),default=0)
    if isinstance(a,list):
        assert len(a)==len(b)
        return max((diff(x,y) for x,y in zip(a,b)),default=0)
    if isinstance(a,(int,float)):
        return abs(a-b)
    assert a==b
    return 0


def main():
    here=Path(__file__).resolve().parent
    server,local=here/"server",here/"local"
    receipt={}
    for name in ("scores","matched_budget","full_direct","iris"):
        a,b=[json.loads((d/(name+".json")).read_text()) for d in (local,server)]
        receipt[name+"_max_value_difference"]=diff(a,b)
        assert receipt[name+"_max_value_difference"]<1e-8
    z=np.load(server/"landmarks.npz")
    scores=json.loads((server/"scores.json").read_text())["scores"]
    values=[]
    for label,entry in scores.items():
        sel=z["method"]==label
        per=[]
        for rep in (4,5):
            s=sel&(z["repeat"]==rep)
            group=[]
            for w in np.unique(z["width"][s]):
                idx=s&(z["width"]==w)
                group.append(float(np.sqrt(z["sse"][idx].sum()/z["n"][idx].sum())))
            per.append(np.mean(group))
        values.append(abs(np.mean(per)-entry["mean"]))
    receipt["erk_summary_recount_max_difference"]=max(values)
    src=json.loads((server/"iris.json").read_text())
    preds=np.load(server/"iris_predictions.npz")
    err=[]
    for s in src.values():
        for fold in s['folds']:
            key=fold['key']
            truth=preds[key+'_truth']
            ix,jx=np.array(list(itertools.combinations(range(len(truth)),2))).T
            observed=truth[ix]-truth[jx]
            for method,expected in fold['stats'].items():
                pred=(preds[key+'_'+method] if method!='zero' else np.zeros_like(truth))
                resid=pred[ix]-pred[jx]-observed
                er=np.sqrt(np.mean(resid**2,axis=1))
                err.append(abs(er.mean()-expected['branch']))
                allow=preds[key+'_seen'][ix]&preds[key+'_seen'][jx]
                assert int(allow.sum())==fold['n_seen']
                if allow.any():
                    err.append(abs(er[allow].mean()-expected['seen']))
                if method!='zero':
                    err.append(abs(np.mean(np.sqrt(np.mean((pred-truth)**2,axis=1)))-expected['endpoint']))
    receipt["iris_recounted_scores"]=len(err)
    receipt["iris_prediction_recount_max_difference"]=max(err)
    assert max(values+err)<1e-12
    hosts=[json.loads((d/"wm989.json").read_text()) for d in (local,server)]
    receipt["wm989_max_host_score_difference"]=diff(*hosts)
    w=np.load(server/"wm989_predictions.npz")
    errors=[]
    for threshold,rows in hosts[1].items():
        for path_id,row in enumerate(rows):
            if "rmse" not in row:
                continue
            forecasts=[w[k] for k in w.files if k.startswith(f"n{threshold}_{path_id}_f")]
            truth, const, own=np.array(forecasts).transpose(1,0,2,3)
            for method,mat in (("mean",const),("own",own),("swapped",own[:,::-1])):
                value=np.mean(np.sqrt(np.mean((mat-truth)**2,axis=-1)))
                errors.append(abs(value-row["rmse"][method]))
    receipt["wm989_recounted_scores"]=len(errors)
    receipt["wm989_recount_max_difference"]=max(errors)
    assert max(max(errors),receipt["wm989_max_host_score_difference"])<1e-8
    (here/"verification.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")
    print(receipt)


if __name__=="__main__":
    main()
