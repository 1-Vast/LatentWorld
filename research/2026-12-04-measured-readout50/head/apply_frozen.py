"""Fit the frozen functional readout on training origins of a new complete-menu study."""
import argparse
import json
from pathlib import Path

import numpy as np
import experiment
from readout import Panel, splits


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel",type=Path,help="NPZ containing ids, stage, start, mid, y, actions and optional rep")
    parser.add_argument("output",type=Path,help="New results directory on the authorized server")
    parser.add_argument("--name",required=True)
    args=parser.parse_args()
    if Path(args.name).name!=args.name:parser.error("name must be a single file stem")
    cfg=json.loads((experiment.HOME/"lock.json").read_text())
    archive=np.load(args.panel,allow_pickle=False)
    d=Panel(args.name,*[archive[k] for k in ("ids","stage","start","mid","y")],archive.get("rep"),list(archive["actions"]))
    assert d.start.shape==d.mid.shape and d.start.ndim==2 and d.y.shape==(len(d.start),len(d.actions))
    assert len(d.ids)==len(d.stage)==len(d.y) and len(set(zip(d.ids,d.stage)))==len(d.y)
    assert len(d.actions)==len(set(d.actions)) and len(d.actions)>=2
    assert all(np.isfinite(x).all() for x in (d.start,d.mid,d.y))
    if d.rep is not None:
        assert d.rep.ndim==3 and d.rep.shape[:2]==d.y.shape and np.isfinite(d.rep).all()
        np.testing.assert_allclose(d.rep.mean(2),d.y)
    assert next(splits(d),None) is not None,"At least two held origins and a training origin are required in one prefix"
    args.output.mkdir(parents=True,exist_ok=False)
    experiment.HOME=args.output.resolve()
    (experiment.HOME/"predictions").mkdir()
    results=experiment.evaluate(d,cfg)
    experiment.dump("summary.json",results)


if __name__=="__main__":main()
