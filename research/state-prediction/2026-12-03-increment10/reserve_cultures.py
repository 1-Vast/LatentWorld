"""Select five donor-disjoint labs by culture-ID hash using eligibility metadata alone."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel",type=Path);ap.add_argument("out",type=Path);args=ap.parse_args()
    with np.load(args.panel) as a:
        count=(a["plate_ids"]!="").sum(2)
        mask=(count[:,:-2]==2)&(count[:,1:-1]==2)&(count[:,2:]>=1)
        cult,donor=a["culture_ids"],a["donor_ids"]
        possible=[g for g in np.unique(cult) if np.min(mask[cult==g].sum(0))>=4]
        possible.sort(key=lambda g:hashlib.sha256(("pooled-repeat/"+g).encode()).digest())
        chosen=[];seen=set()
        for g in possible:
            people=set(donor[(cult==g)&mask.any(1)])
            if not seen & people:
                chosen.append(str(g));seen.update(people)
                if len(chosen)==5:break
    if len(chosen)!=5:raise ValueError("Too few independent cultures")
    args.out.write_text(json.dumps(dict(eligible_in_hash_order=possible,held=chosen,n_donors=len(seen),
        selection="Culture ID hash, >=4 double-measured windows at each candidate origin, exclude donor overlap among reserved groups; no expression values read."),indent=2)+"\n")
    print(" ".join(chosen))
