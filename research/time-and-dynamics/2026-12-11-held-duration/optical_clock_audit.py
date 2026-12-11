"""Verify the recorded time axes and documented pulse clocks independently of fitting."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def run(root,out):
    panels=[]
    for tag in ("irregular","beas","beas/rep2"):
        pattern="min*.npz" if tag=="irregular" else "202*.npz"
        panels.extend(sorted((root/tag).glob(pattern)))
    records={}; seconds=[]
    for path in panels:
        with np.load(path,allow_pickle=False) as f:
            time,light=f["time"],f["light"]
            np.testing.assert_array_equal(np.diff(time),np.ones(len(time)-1))
            pulses=time[np.flatnonzero((light>0)&(np.r_[0,light[:-1]]==0))]
            if "pulse_seconds" in f:
                clock=f["pulse_seconds"]
                np.testing.assert_array_equal(clock%60,np.zeros(len(clock)))
                np.testing.assert_array_equal(pulses,clock//60)
                np.testing.assert_array_equal(np.sort(f["receptor_frame_seconds"]),np.sort(clock))
                seconds.append(clock)
            gaps=np.diff(pulses)
            records[path.relative_to(root).as_posix()]=dict(pulses=len(pulses),tracked=len(f["track"]),
                   gaps={int(g):int(n) for g,n in zip(*np.unique(gaps,return_counts=True))},
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    assert len(seconds)==8 and len(records)==12
    assert all(np.array_equal(x,seconds[0]) for x in seconds)
    out.write_text(json.dumps(dict(panels=records,beas_distinct_schedules=1,beas_acquisition_dates=4),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--panels",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.panels,a.out)
