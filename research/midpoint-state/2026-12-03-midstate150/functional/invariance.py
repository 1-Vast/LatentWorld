"""A within-window exchange test with a fixed decoder and an exact null."""
import json
from pathlib import Path

import numpy as np

from data import Panel
from estimator import Study
from rounds import groups, summarize
from test_frozen import draw_swaps


def contrasts(p,ids,y):
    return np.array([(y[row,1]-y[row,0]).mean() for row in p.blocks(ids)])


def main():
    c=json.loads(Path("frozen.json").read_text())["world"]
    p=Panel()
    study=Study(p)
    f=study.fit(c,p.dev)
    original=study.x.copy()
    ret={}
    for name,ids in (("Howard",p.serial),("Yang",p.yang)):
        swaps=draw_swaps(p,ids,64,19720509)
        def evaluate():
            own=contrasts(p,ids,f.deploy(f.open_z))
            other=np.stack([contrasts(p,ids,f.deploy(f.open_z[ix])) for ix in swaps])
            return np.max(np.abs(own-other),axis=0).tolist()
        study.x=original.copy()
        actual=evaluate()
        z=f.open_z.copy()
        for row in p.blocks(ids):
            z[row]=z[row].mean(0)
            study.x[row]=original[row].mean(0)
        affine=evaluate()
        assert max(affine)<1e-12
        study.x=original.copy()
        ret[name]=dict(own_minus_permuted_max_per_window=actual,
            same_origin_in_second_readout_max_per_window=affine,
            state_replaced_by_window_mean=summarize(groups(p,ids,f.deploy(z))))
    study.x=original
    Path("invariance.json").write_text(json.dumps(ret,indent=2))
    print(ret)


if __name__=="__main__":main()
