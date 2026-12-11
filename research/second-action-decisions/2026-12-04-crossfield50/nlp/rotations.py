"""Check 16 prespecified rotations of the marginal rank coordinates on the same archives."""
import json
from pathlib import Path
import numpy as np
import run


def main():
    output={}
    for folder in sorted(Path('primary').iterdir()):
        if not folder.is_dir():continue
        scores=[];original=[];nchange=[]
        for seed in range(1,17):
            rr=[];oo=[];changed=0
            for path in folder.glob('*-anchored_self.npz'):
                with np.load(path) as d:
                    u,w=run.scrambled(d['scenarios'],d['weight'],seed)
                    direct=run.evaluate(run.make(d['scenarios'],d['weight']),d['target'])
                    new=run.evaluate(run.make(u,w),d['target'])
                    rr.append(new['energy']);oo.append(direct['energy'])
                    changed+=int(direct['pick_tail']!=new['pick_tail'])
            scores.append(np.mean(rr));original.append(np.mean(oo));nchange.append(changed)
        output[folder.name]=dict(original=original[0],scrambled=scores,lower=sum(int(s<original[0]) for s in scores),
                                 severe_risk_decisions_changed=nchange)
    Path('rotations.json').write_text(json.dumps(output,indent=2))


if __name__=='__main__':main()
