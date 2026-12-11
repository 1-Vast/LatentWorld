"""Replay the earlier shared-slope readout at exactly the new model's budgets."""
import json
from pathlib import Path
import sys

import numpy as np

from fish_joint import branch, describe, fit_predict, q_value, read_cells
from fish_midpoint import UNITS
from kernel import QREAD, forecasts, histograms


def run(workbook,folder):
    rows=json.loads((folder/"predictions.json").read_text())
    panels,_,_=read_cells(workbook)
    tested=[]
    poison_checks=0
    for r in rows:
        visible=r["visible"]
        other={"all":"all","A":"B","B":"A"}[visible]
        held=list(UNITS).index(r["held"])
        tr=np.flatnonzero(np.arange(len(UNITS))!=held)
        t=np.array(r["threshold"])
        if r["split"]=="full":
            x=describe(panels[visible],t)[0][:,:2]
            y=q_value(describe(panels[other],t)[0][:,2:])
            expected=np.array(r["target"])@QREAD
            np.testing.assert_allclose(expected,y[held],atol=1e-13,rtol=0)
            p, _=fit_predict(x,y,tr,np.array([held]))
            observed=branch(y[held:held+1])[0]
            summaries={}
            for name,(endpoint,contrast,_) in p.items():
                c=branch(endpoint)[0] if contrast is None else contrast[0]
                summaries[name]=((c-observed)**2).tolist()
            tested.append(dict(held=r["held"],visible=visible,legacy=summaries))
        if visible=="A" and held==0:
            p=histograms(panels[visible],t)[:,:2]
            q=histograms(panels[other],t)[:,2:]
            q[held]=np.array([0,0,0,0,0,0,0,1.])
            omitted=sorted(set((0,1,2))-set(r["routes"]))
            for arm in omitted:
                q[:,arm]=np.array([1.,0,0,0,0,0,0,0])
            pred,_,_=forecasts(p,q,tr,held,tuple(r["routes"]))
            for model,v in pred.items():
                np.testing.assert_array_equal(v,np.array(r["forecasts"][model]))
                poison_checks+=1
    receipt={}
    for budget in ("all","matched"):
        block=[r for r in tested if (r["visible"]=="all")== (budget=="all")]
        receipt[budget]={k:np.sqrt(np.mean([r["legacy"][k] for r in block],axis=0)).tolist() for k in block[0]["legacy"]}
    return dict(score_columns=["B_rmse","H_rmse"],folds=len(tested),legacy=receipt,forbidden_label_checks=poison_checks)


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
