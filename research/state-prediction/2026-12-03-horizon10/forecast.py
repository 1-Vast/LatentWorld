"""Replay the published Cuomo research weights on an already standardized RNA origin."""
import argparse
from pathlib import Path
import sys

import numpy as np

from transition import TimeMaps


def main(args):
    sys.path.insert(0,str(args.previous.resolve()))
    from model import World
    base = World.load(args.model/"base.npz")
    weights = "direct.npz" if args.route=="direct" else "open.npz"
    with np.load(args.model/weights,allow_pickle=False) as a:
        transition = TimeMaps(base,{1:a["map1"],2:a["map2"]},{1:a["bend1"],2:a["bend2"]},a["scale"])
    with np.load(args.input,allow_pickle=False) as a:
        probability, states = base.initial_state(a["source"],a["genes"])
    hours = [24,24] if args.route=="open" else [48]
    predictions = []
    for duration in hours:
        states = tuple(transition.step(state,duration//24) for state in states)
        predictions.append(base.readout(states,probability))
    np.savez_compressed(args.out,prediction=np.stack(predictions,axis=1),elapsed_hours=np.cumsum(hours),
                        origin_probability=probability,genes=base.a["genes"])


if __name__=="__main__":
    here=Path(__file__).resolve().parent
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--previous",type=Path,default=here.parent/"time-and-duration/2026-12-02-latent-time10/main")
    ap.add_argument("--model",type=Path,default=here/"model")
    ap.add_argument("--route",choices=("open","direct","same_direct"),default="open")
    ap.add_argument("--input",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    main(ap.parse_args())
