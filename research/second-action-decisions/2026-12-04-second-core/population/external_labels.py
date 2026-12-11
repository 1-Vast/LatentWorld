"""Fetch CD34 author labels, matching RNA barcodes in the archived order."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import h5py
import numpy as np
SOURCE=Path("/root/autodl-tmp/lcw_three_tests_20261202a")
sys.path.insert(0,str(SOURCE))
from multiome_read import RangedFile


def fetch(pair):
    donor,day=pair
    path=Path("author-category-"+str(donor)+"-"+str(day)+".npz")
    if path.exists():
        with np.load(path) as f:return f["label"],int(f["bytes"])
    with RangedFile(donor,day) as reader,h5py.File(reader) as f:
        o=f["mod/rna/obs"]; raw=o["cell_type"][:64]
        labels=o["__categories/cell_type"].asstr()[:][raw] if raw.dtype.kind in "iu" else raw.astype(str)
        bar=o["_index"].asstr()[:64]
        with np.load(SOURCE/"multiome-source"/(str(donor)+"-"+str(day)+".npz")) as z:
            np.testing.assert_array_equal(bar,z["rbar"][:64])
        source=reader.transferred
    np.savez_compressed(path,label=labels.astype(str),bytes=source)
    print(str(donor)+"/"+str(day),source,flush=True)
    return labels,source


if __name__=="__main__":
    keys=[(d,t) for d in (13176,27678,31800,32606) for t in (2,3,7)]
    with ProcessPoolExecutor(max_workers=4) as ex: records=list(ex.map(fetch,keys))
    labels=np.stack([v for v,_ in records]);print(np.unique(labels,return_counts=True))
    # Map author mature/committed labels into two competing outcomes (erythromegakaryocytic vs remaining).
    def category(v):
        v=v.lower()
        if v in ("hsc","hspc"):return 0
        if v in ("eryp","mkp"):return 2
        return 1
    y=np.vectorize(category)(labels)
    np.savez_compressed("CD34-author-classes.npz",label=y,original=labels,donors=[str(x) for x,t in keys],
        time=[t*24 for x,t in keys],bytes=[n for _,n in records])
