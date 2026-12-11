import itertools
import json
import sys
from pathlib import Path

import numpy as np

from population import GRID, PANELS, STUDIES, Ridge, Transfer, avg, decode, feature, ordinary, score, weights


class GeneRetention:
    def __init__(self, x, y, r, w, gain, lam, kind):
        values = decode(x, r)
        self.r = r
        self.xm = avg(w, values)
        self.ym = avg(w, y)
        dx = values - self.xm
        var = avg(w, dx**2)
        self.k = np.clip(avg(w, dx*(y-self.ym)) / (var + gain*np.mean(var) + .00001), -2., 2.)
        self.extra = Ridge(feature(x, r), y - self.base(x), w, lam, kind)

    def base(self, x):
        return self.ym + self.k * (decode(x, self.r) - self.xm)

    def __call__(self, x):
        return self.base(x) + self.extra(feature(x, self.r))


def main(root):
    result = {}
    for study in STUDIES:
        panel = np.load(PANELS / (study + ".npz"))
        culture = panel["culture"]
        result[study] = {}
        for t,u in ((0,2),(0,1),(1,2)):
            groups = {}
            for f in range(5):
                a = np.load(root / f"{study}-{f}.npz")
                tr,va,te = [a[k] for k in ("train","valid","test")]
                r0, r1 = a["ref"][[t,u]]
                x, y = a["state"][:,t], a["state"][:,u]
                targets = panel["full"][:,u]
                w = weights(culture[tr])
                best = {}
                def keep(name, params, fn):
                    err = score(fn(x[va]), targets[va], culture[va])
                    if name not in best or err < best[name][0]:
                        best[name] = (err, params, fn)
                for gain,lam,kind in itertools.product((.1,1.,10.),GRID,("linear","rbf")):
                    params = gain,lam,kind
                    m = Transfer(x[tr],y[tr],r0,r1,w,*params)
                    keep("route", params, lambda v,m=m:decode(m(v),r1))
                    m = GeneRetention(x[tr],targets[tr],r0,w,*params)
                    keep("gene", params, m)
                for mode,lam,kind in itertools.product(("full","mass","centered"),GRID,("linear","rbf")):
                    m = ordinary(x[tr],targets[tr],r0,w,lam,kind,mode)
                    keep("ordinary", (mode,lam,kind), m)
                output = {k:item[2](x[te]) for k,item in best.items()}
                for routing in ("identity", "permuted"):
                    m = Transfer(x[tr],y[tr],r0,r1,w,*best["route"][1], routing=routing)
                    output[routing] = decode(m(x[te]), r1)
                np.savez_compressed(root / f"direct-{study}-{t}-{u}-{f}.npz", **output,
                                    actual=targets[te], test=te, groups=culture[te])
                for g in set(culture[te]):
                    ix = culture[te] == g
                    groups[str(g)] = {k:score(v[ix],targets[te][ix],culture[te][ix]) for k,v in output.items()}
            scores = {k:np.mean([s[k] for s in groups.values()]) for k in next(iter(groups.values()))}
            wins = {k:sum(s["route"] < s[k] for s in groups.values()) for k in scores}
            result[study][f"{t}-{u}"] = {"scores":scores,"route_wins":wins,"groups":groups}
    (root.parent / "direct.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
