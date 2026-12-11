"""Re-run the frozen optical folds at two physically different time-constant priors."""
import argparse
from pathlib import Path

import numpy as np

import optical_duration as duration


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    for fast,slow in ((2.,10.),(5.,25.)):
        if fast>=slow:
            raise ValueError("Expected fast/slow time constants")
        duration.TAU_FAST,duration.TAU_SLOW=fast,slow
        peak=np.log(slow/fast)/(1/fast-1/slow)
        duration.PEAK_MIN=peak
        duration.PEAK_SCALE=np.exp(-peak/slow)-np.exp(-peak/fast)
        folder=args.out/f"fast{int(fast)}_slow{int(slow)}"
        duration.run(argparse.Namespace(panels=args.panels,out=folder,audit_only=False,verify_only=False))
