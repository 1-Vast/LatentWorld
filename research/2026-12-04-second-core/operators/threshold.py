"""Rotate an aggregate calibration mixture, check separability and evaluate stable order changes."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/"calibration"))
from probe import CALIBRATION, EXCLUDE, panel
import numpy as np


def run():
    rows=[]
    observed_shapes=[]
    for system in CALIBRATION:
        data=panel(system)
        p=data["p"][:,1]
        for start in (8,20):
            for dose in range(3):
                a,b=start+dose,start+dose+3
                if {a,b}&EXCLUDE[system]:
                    continue
                observed=data["total"][a]-data["total"][b]
                assert np.all(np.diff(p)>0) and np.isfinite(observed).all()
                changes=int(np.count_nonzero(np.diff(np.sign(observed))))
                observed_shapes.append(dict(system=system,arm=a+1,sign_changes=changes))
                for calibrator in range(3):
                    gains=np.exp(data["g"][[a,b],calibrator,:])
                    dS,dR=gains[0]-gains[1]
                    crossover=float(dS/(dS-dR)) if dS!=dR else None
                    for target in range(3):
                        if calibrator==target:
                            continue
                        totals=gains@np.array([1-p[target],p[target]])
                        control=observed[calibrator]
                        inferred=float(np.log(totals[0]/totals[1]))
                        # For fixed positive growth factors the sign is affine in the target fraction.
                        assert np.sign(inferred)==np.sign(dS+(dR-dS)*p[target])
                        outcome=float(observed[target])
                        rows.append(dict(system=system,arm=a+1,source=calibrator,target=target,
                            source_fraction=float(p[calibrator]),target_fraction=float(p[target]),crossover=crossover,
                            correct=bool(inferred*outcome>0),carry_correct=bool(control*outcome>0),
                            cost=abs(outcome)*float(inferred*outcome<0),carry_cost=abs(outcome)*float(control*outcome<0)))
    def metrics(records):
        return dict(comparisons=len(records),hits=sum(x["correct"] for x in records),
                    carry_hits=sum(x["carry_correct"] for x in records),mean_cost=np.mean([x["cost"] for x in records]),
                    carry_cost=np.mean([x["carry_cost"] for x in records]))
    summary={str(i):metrics([x for x in rows if x["source"]==i]) for i in range(3)}
    summary.update(order_menus=len(observed_shapes),observed_multiple_flips=sum(x["sign_changes"]>1 for x in observed_shapes),
                   observed_one_flip=sum(x["sign_changes"]==1 for x in observed_shapes))
    Path("threshold-predictions.json").write_text(json.dumps(dict(menus=observed_shapes,results=rows),indent=2))
    Path("threshold.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    run()
