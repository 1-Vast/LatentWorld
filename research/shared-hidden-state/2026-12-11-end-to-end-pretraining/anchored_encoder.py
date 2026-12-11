"""Test whether constraining end-to-end adaptation recovers validation performance."""
import argparse
import json
from pathlib import Path

import numpy as np

import joint_encoder as base


LAMBDAS=(.05,.2,1.,5.)
FOCUS=("flow_joint","flow_gradual","fixed_flow_joint","direct_joint")


def fit_all(a):
    a.out.mkdir(exist_ok=True,parents=True)
    original_objective=base.objective
    original_fit=base.train_model
    candidates={"unanchored":json.loads((a.prior/"summary.json").read_text())}
    for strength in LAMBDAS:
        def fit(q0,data,cov,arm,kind,fixed_generator=False):
            if arm not in ("joint","gradual"):
                return original_fit(q0,data,cov,arm,kind,fixed_generator)
            def objective(q,log_rate,data,cov,replay,kind):
                o=original_objective(q,log_rate,data,cov,replay,kind)
                overlap=q0.T@q
                distance=1.-np.sum(overlap**2)/q.shape[1]
                o["loss"]+=strength*distance
                o["q"]-=2*strength/q.shape[1]*(q0@overlap)
                return o
            base.objective=objective
            try:
                return original_fit(q0,data,cov,arm,kind,fixed_generator)
            finally:
                base.objective=original_objective
        base.train_model=fit
        folder=a.out/f"lambda_{strength}"
        try:
            base.run(argparse.Namespace(edges=a.edges,geometry=a.geometry,out=folder))
        finally:
            base.train_model=original_fit
        candidates[str(strength)]=json.loads((folder/"summary.json").read_text())
    report={}
    for arm in FOCUS:
        compare={}
        for label,s in candidates.items():
            v=s["scores"][arm]
            compare[label]=dict(validation_open=v["val"]["all"]["open"],
                                test=v["test"]["all"],
                                angle=s["training"][arm]["largest_principal_angle_deg"])
        chosen=min(compare,key=lambda label:compare[label]["validation_open"])
        report[arm]=dict(validation_selected=chosen,scores=compare)
    (a.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("edges","geometry","prior","out"):
        p.add_argument("--"+f,type=Path,required=True)
    a=p.parse_args()
    fit_all(a)
