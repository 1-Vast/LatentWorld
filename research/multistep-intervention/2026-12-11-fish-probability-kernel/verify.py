"""Independently verify saved probability predictions and composition."""
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import poisson

BITS=np.array(list(product((0,1),repeat=3)))
READ=(BITS[:,0]*BITS[:,1]+BITS[:,0]*BITS[:,2]+BITS[:,1]*BITS[:,2])/3
ACT=(0,1,1)
HIST=(1,0,1)


def uniformize(q,t):
    rate=float(np.max(-np.diag(q)))
    step=np.eye(len(q))+q/rate
    cutoff=int(poisson.ppf(1-1e-14,rate*t))
    term=np.eye(len(q))*np.exp(-rate*t)
    cumulative=term.copy()
    for n in range(1,cutoff+1):
        term=term@step*(rate*t/n)
        cumulative+=term
    return cumulative


def run(folder):
    receipt=json.loads((folder/"scores.json").read_text())
    records=json.loads((folder/"predictions.json").read_text())
    replay_errors=[]
    score_errors=[]
    moment_errors=[]
    sums=[]
    count_probability=0
    for row in records:
        cut=np.asarray(row["cut"])
        target=np.asarray(row["target"])
        for model,p in row["forecasts"].items():
            p=np.asarray(p)
            sums.append(float(np.max(abs(p.sum(1)-1))))
            assert p.min()>=-1e-13
            count_probability+=len(p)
            e=(p-target)@READ
            score_errors.extend([abs((e[2]-e[0])**2-row["scores"][model]["B_mse"]),
                                 abs((e[2]-e[1])**2-row["scores"][model]["H_mse"]),
                                 abs(np.mean((p-target)**2)-row["scores"][model]["distribution_mse"])])
        for a in range(2):
            ids=np.flatnonzero(np.array(ACT)==a)
            z=cut[np.asarray(HIST)[ids]]
            anchor=row["weights"][f"{a}_anchor"]
            for tag in ("product_flow","coupled_flow"):
                o=row["weights"][f"{a}_{tag}"]
                q=np.asarray(o["generator"])
                np.testing.assert_allclose(q.sum(1),0,atol=1e-13,rtol=0)
                assert np.min(q-np.diag(np.diag(q)))>=0
                direct=uniformize(q,1.)
                two=uniformize(q,.25)@uniformize(q,.75)
                forecast=np.asarray(row["forecasts"][tag])[ids]
                replay_errors.extend([np.max(abs(z@direct-forecast)),np.max(abs(z@two-forecast))])
                label="anchor_product" if tag=="product_flow" else "anchor_coupled"
                ratio=(z@direct+.01)/(np.asarray(anchor["input_mean"])@direct+.01)
                pred=(np.asarray(anchor["target_mean"])+.01)*ratio
                replay_errors.append(np.max(abs(pred/pred.sum(1,keepdims=True)-np.asarray(row["forecasts"][label])[ids])))
                if tag=="product_flow":
                    for j,k in ((0,1),(0,2),(1,2)):
                        def cov(x):
                            return x@(BITS[:,j]*BITS[:,k])-(x@BITS[:,j])*(x@BITS[:,k])
                        qj=direct@BITS[:,j]
                        qk=direct@BITS[:,k]
                        sj=qj[BITS[:,j]==1].mean()-qj[BITS[:,j]==0].mean()
                        sk=qk[BITS[:,k]==1].mean()-qk[BITS[:,k]==0].mean()
                        moment_errors.append(np.max(abs(cov(forecast)-sj*sk*cov(z))))
    assert len(records)==54 and receipt["half_cells"]==25
    result=dict(folds=len(records),route_probabilities=count_probability,
                scalar_scores=len(score_errors),state_replay_checks=len(replay_errors),
                covariance_identity_checks=len(moment_errors),max_mass_error=max(sums),
                max_score_error=max(score_errors),max_replay_error=max(replay_errors),
                max_covariance_error=max(moment_errors))
    assert max(sums+score_errors+replay_errors+moment_errors)<1e-12
    return result


if __name__=="__main__":
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
