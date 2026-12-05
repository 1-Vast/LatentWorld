"""Read measured parent and child tags on the same cells. Count matching groups by day."""
from pathlib import Path
from itertools import combinations
import json

import h5py
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

SOURCE = Path("/root/autodl-tmp/lcw_core_transport.bwEjGOBH/biddy/data.h5ad")

def read():
    with h5py.File(SOURCE) as h:
        def csr(g):
            return csr_matrix((g["data"][:], g["indices"][:], g["indptr"][:]),shape=g.attrs["shape"])
        def labels(k):
            group=h["obs"]
            codes=group[k][:]
            values=group["__categories"][k][:].astype(str)
            result=np.full(len(codes),"",dtype=object)
            result[codes>=0]=values[codes[codes>=0]]
            return result
        df = pd.DataFrame({k:labels(k) for k in ("barcode_day0","barcode_day3","barcode_day13","time_info","state_info")})
        df.columns=["parent","child","grandchild","day","fate"]
        df["day"]=df.day.str[3:].astype(int)
        return df, csr(h["X"]), h["var/_index"][:].astype(str)

def clean(df):
    out=df[(~df.parent.isin(["","NA","nan"])) & (~df.child.isin(["","NA","nan"]))].copy()
    grouped=out.groupby("child").parent.apply(set)
    return out[out.child.isin([k for k,v in grouped.items() if len(v)==1])]

if __name__=="__main__":
    df,x,genes=read()
    print(df.groupby(["day","fate"]).size(),flush=True)
    joint=clean(df)
    print("range", len(df),len(joint),df.parent.unique()[:12],flush=True)
    panel=joint.pivot_table(index=["parent","child"],columns="day",values="fate",aggfunc="count",fill_value=0)
    results={}
    for days in combinations(sorted(df.day.unique()),3):
        use=(panel[list(days)]>0).all(axis=1)
        out=panel[use]; sizes=out.groupby(level=0).size()
        results[str(days)]={"parents":len(sizes),"children":len(out),"sister_parents":int((sizes>=2).sum()),
                            "sibling_children":int(sizes[sizes>=2].sum())}
    print(results,flush=True)
    meta={"shape":x.shape,"dates":sorted(map(int,df.day.unique())),
          "cell_times_outcomes":{str(k):v for k,v in df.groupby(["day","fate"]).size().to_dict().items()},
          "all_cells":len(df),"unambiguous_joint_tag_cells":len(joint),"time_coverage":results}
    Path("schema.json").write_text(json.dumps(meta,indent=2))
