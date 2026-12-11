"""Check whether the actual 3 and 4 day windows sample equal daily responses."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import logsumexp

from composition import CALIBRATION, TIMES


def audit(root, output):
    report={}
    with np.load(root/"predictions.npz",allow_pickle=False) as f:
        for name in CALIBRATION:
            # Same cultures, continuous action, same weekly comparison.
            n=f[name+".counts"][:,:8]
            a=logsumexp(np.log(n),axis=-1)
            differences=np.diff(a,axis=0)
            rates=differences/np.diff(TIMES)[:,None,None]
            delta=rates[1::2]-rates[0::2]
            means=np.nanmean(delta,axis=(1,2))
            report[name]=dict(rate_difference_3d_minus_4d_per_day=np.nanmean(delta),
                              rms_difference_per_day=np.sqrt(np.nanmean(delta**2)),
                              by_week=means.tolist(),positive_cells=int(np.sum(delta>0)),
                              negative_cells=int(np.sum(delta<0)),n=int(np.isfinite(delta).sum()))
    output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ecology",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    audit(a.ecology,a.out)
