"""Separate the two-coordinate information limit, source covariance calibration and replay."""
import argparse
import json
from pathlib import Path
import numpy as np
from coordinates import load,features,matrix,moment,summary,unitweights


def audit(study,path):
    blocks,middle,future,keep_m,keep_y,ids,folds,stage,_=load(study)
    data=np.load(path/study/"predictions.npz")
    results={};upper=[];direct=[];corrected=[];pos=[];difference=0.;purity=[]
    for fold in range(5):
        weights=np.load(path/study/f"weights-{fold}.npz")
        te=weights["rows"];tr=weights["tr"];tm=weights["tm"];both=weights["both"]
        axes=weights["axes"];mu=weights["mu"];phi=features(blocks,ids,np.flatnonzero(folds!=fold))
        assert np.array_equal(data["y"][np.isin(data["rows"],te)],future[te])
        idx=np.array([np.flatnonzero(data["rows"]==r).item() for r in te])
        assert not set(ids[te])&set(ids[tr])
        rank_projection=mu+((future[te]-mu)@axes.T)@axes
        upper.append(rank_projection);pos.extend(te)
        yc=future[te]-mu
        purity.append(float(np.sum(((yc@axes.T)**2)*unitweights(ids[te])[:,None])/
                            np.sum(yc**2*unitweights(ids[te])[:,None])))
        for name in ("rank2_direct","corrected","teacher_shuffled","plain_distill"):
            predictions=mu+phi[te]@(weights[name]@axes)
            difference=max(difference,float(abs(predictions-data[name][idx]).max()))
        compact=(future-mu)@axes.T
        measure=matrix(phi,ids,tr)
        teacher=np.zeros_like(compact);teacher[tm]=weights["teacher"]
        base=moment(phi,compact,ids,tr)
        adjust=.5*(moment(phi,teacher,ids,tm)-moment(phi,teacher,ids,both))
        direct.append(mu+phi[te]@np.linalg.solve(measure,base)@axes)
        corrected.append(mu+phi[te]@np.linalg.solve(measure,base+adjust)@axes)
    ix=np.array(pos)
    for k,v in (("oracle_rank2",upper),("direct_labeled_gram",direct),("corrected_labeled_gram",corrected)):
        results[k]=float(np.mean(list(summary(ids[ix],np.concatenate(v),future[ix]).values())))
    assert difference<1.e-8
    return dict(scores=results,heldout_fraction_energy_first_two_by_fold=purity,
                scored_rows=len(ix),checkpoint_replay_max=difference)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("out",type=Path);a=p.parse_args()
    res={k:audit(k,a.out) for k in ("larry","sciplex")}
    (a.out/"coordinate-audit.json").write_text(json.dumps(res,indent=2))
    print(res)
