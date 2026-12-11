"""Check whether supervision rankings depend on the unmeasured common start."""
import argparse
import json
from pathlib import Path

import numpy as np

import wm_rollout


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wm-run",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    results={}
    for key,origin in (("low",(.4,.3,.2,.1)),("high",(.1,.2,.3,.4))):
        wm_rollout.ORIGIN=np.asarray(origin)
        folder=args.out/key
        wm_rollout.run(argparse.Namespace(wm_run=args.wm_run,out=folder))
        full=json.loads((folder/"summary.json").read_text())
        results[key]={m:{k:v["value"] for k,v in scores.items()
                         if k in ("teacher_open","joint_open","teacher_marker16","joint_marker16",
                                  "teacher_wide","joint_wide")}
                      for m,scores in full["scores"].items()}
    (args.out/"summary.json").write_text(json.dumps(results,indent=2)+"\n")


if __name__=="__main__":
    main()
