"""Exact finite-support tilt + unpaired metrics + OT demonstration, synthetic only."""
import argparse
import json
from pathlib import Path
import numpy as np
from lcw_mechanism.evaluation.distribution import EvaluationSpec, evaluate_populations
from .tilt import finite_support_tilt
from .transport import balanced_sinkhorn


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--out",required=True)
    args=parser.parse_args();out=Path(args.out)
    if out.exists():raise FileExistsError("Use a new result path")
    out.parent.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(71)
    train=rng.gamma(2.,.5,(100,3));source=rng.gamma(2.,.5,(37,3))
    field=np.array([.1,-.2,.15])
    predicted=finite_support_tilt(source,field)
    # Different number of cells, independent sampling; no row-wise loss.
    indices=rng.choice(len(source),size=43,p=predicted.weights)
    target=source[indices]
    spec=EvaluationSpec.fit_training(train,training_id="synthetic_train71",n_projections=16)
    scores=evaluate_populations(source,target,spec=spec,prediction_weights=predicted.weights,
                                 prediction_sampling="deterministic",observed_sampling="iid")
    cost=((source[:,None,:]-target[None,:,:])**2).sum(-1)
    transport=balanced_sinkhorn(cost,source_weights=predicted.weights,epsilon=.3)
    result={"synthetic_only":True,"tilt":predicted.to_dict(),"scores":scores,
            "transport":{"max_marginal_error":transport.max_marginal_error,"iterations":transport.iterations,
                         "interpretation":transport.interpretation},
            "target_used_to_infer_field":False,"notes":["Known artificial field supplied; this is not drug prediction evidence.",
              "Finite-support tilt only reweights the source atoms.","An OT plan is not an observed cell pairing."]}
    out.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps({"synthetic_only":True,"energy_v":scores["metrics"]["energy_v"],"max_marginal_error":transport.max_marginal_error}))

if __name__=="__main__":main()
