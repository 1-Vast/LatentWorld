"""Check the analytic four-step moments and the exclusive use of single drug fits."""
import json
from pathlib import Path
import numpy as np
import variance as v


def main():
    errors, fits = [], []
    scores = json.loads(Path("scores.json").read_text())
    for line in v.CALIBRATION:
        data = np.ascontiguousarray(v.counts(line))
        changed = data.copy()
        changed[8:] *= np.random.default_rng(123).uniform(.5,1.5,size=data[8:].shape)
        for i in range(3):
            p = {a:v.estimate(data,i,a) for a in range(1,5)}
            for a in p:
                fits.extend(abs(np.asarray(p[a])-v.estimate(changed,i,a)))
            seed = np.nanmean(data[1:5,i,:,0])
            for rec in scores[line]["pairs"]:
                if rec["mix"] != i:
                    continue
                for idx,path in enumerate(v.schedules()[[rec["pair"],rec["pair"]+3]]):
                    m,q1,q2 = np.asarray([p[z] for z in path]).T
                    branch = sum(q1[j]*np.prod(m[:j])*np.prod(m[j+1:]**2) for j in range(4))/seed
                    shared = np.prod(m**2+q2)-np.prod(m**2)
                    errors.extend(abs(np.array([branch,shared])-rec["predicted"][idx]))
    assert max(errors)<1.e-8 and max(fits)==0
    record = dict(moment_checks=len(errors),maximum_absolute_error=max(errors),
                  protected_fit_checks=len(fits),maximum_protected_change=max(fits))
    Path("verification.json").write_text(json.dumps(record,indent=2))
    print(record)


if __name__=="__main__":
    main()
