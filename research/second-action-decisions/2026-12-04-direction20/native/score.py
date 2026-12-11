"""Score each real culture once; independently read future labels from the original panel."""
import argparse
import json
from pathlib import Path

import numpy as np


def score(root, source):
    result={}
    for study in ("cuomo","jerber"):
        d=[dict(np.load(root/f"{study}-{i}.npz")) for i in range(5)]
        keys=list(d[0])
        x={k:np.concatenate([p[k] for p in d]) for k in keys}
        src=np.load(source/f"{study}.npz")
        ids=x["rows"];g=x["group"];groups=np.unique(g)
        assert sorted(ids)==list(range(len(src["culture"])))
        np.testing.assert_array_equal(src["culture"][ids],g)
        truth=src["full"][ids,2]; mid=src["full"][ids,1]
        np.testing.assert_array_equal(truth,x["truth"]);np.testing.assert_array_equal(mid,x["true_mid"])
        methods=keys[:keys.index("truth")]
        def grouped(v):
            return np.array([np.sqrt(np.mean(v[g==c])) for c in groups])
        raw={n:grouped((x[n]-truth)**2) for n in methods}
        table={n:{"mean":float(v.mean()),"wins_base":int(np.sum(v<raw["base"]-1e-10)),
                  "per_culture":v.tolist()} for n,v in raw.items()}
        mat=lambda v: [float(np.median(v)),float(np.min(v)),float(np.max(v))]
        checks=[json.loads((root/f"{study}-{i}.json").read_text()) for i in range(5)]
        geom={k:{"dim":mat(x["geometry"+k][:,0]),"compatible_cos":mat(x["geometry"+k][:,1]),
                 "unconstrained_future_fraction":mat(x["geometry"+k][:,2])} for k in ("4","16","128")}
        rng=np.random.default_rng(2841)
        draws=rng.integers(0,len(groups),size=(5000,len(groups)))
        paired={}
        for a,b in (("joint","base"),("joint","direct"),("joint","direction_matched"),
                    ("joint","swapped_joint_matched"),("joint","random_joint_matched"),
                    ("memory","free_memory")):
            v=raw[a]-raw[b]
            paired[a+"-"+b]={"diff":float(v.mean()),"wins":int(np.sum(v < -1e-10)),
                              "tie":int(np.sum(abs(v)<=1e-10)),
                              "descriptive_95":np.quantile(v[draws].mean(1),[.025,.975]).tolist()}
        result[study]={"groups":groups.tolist(),"histories":len(ids),"metrics":table,"geometry":geom,
               "fold_parameters":checks,"paired":paired,
               "finite_halfstep_relative_remainder":{"midpoint":mat(x["linear_error"][:,0]),
                                                     "future":mat(x["linear_error"][:,1])},
               "median_cos_before_after":[float(np.median(x[n])) for n in ("cos_origin","cos_dir")],
               "middle_rmse_before_after":[float(grouped((x[n]-mid)**2).mean()) for n in ("stage_base","stage_dir")]}
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("results",type=Path);p.add_argument("source",type=Path)
    p.add_argument("out",type=Path);a=p.parse_args()
    a.out.write_text(json.dumps(score(a.results,a.source),indent=2,allow_nan=False))
