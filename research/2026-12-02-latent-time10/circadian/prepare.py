"""Export sample-wise expression ranks and independent melatonin phase from the authors' RData."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pyreadr
from scipy.stats import rankdata


def main(source,out,confirmation=False):
    data=pyreadr.read_r(str(source))
    meta=data["all.meta"]
    selected=meta.study.isin(("TrTe","V1")) & (meta.cond==1)
    if confirmation:
        selected |= (meta.study=="V3") & (meta.cond==0)
    meta=meta.loc[selected].copy()
    expr=data["all.expr"].loc[:,meta.samp].T
    assert np.array_equal(expr.index.values,meta.samp.values)
    val=expr.to_numpy(dtype=float)
    rank=rankdata(val,axis=1,nan_policy="omit")
    rank=(rank-.5)/np.isfinite(val).sum(1)[:,None]
    study=meta.study.to_numpy(str)
    name=meta.ID.to_numpy(str)
    assert all("Sleep Extension" in v for v in name[study=="TrTe"])
    assert all("In phase with respect to melatonin" in v for v in name[study=="V1"])
    np.savez_compressed(out,rna=rank.astype("f4"),genes=expr.columns.to_numpy(str),
                        accession=meta.samp.to_numpy(str),study=study,
                        ids=np.array([v.split(".")[0] for v in name]),phase=meta.CPhrs.to_numpy(float),
                        local=meta.LocalTime.to_numpy(float),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("out",type=Path)
    ap.add_argument("--confirmation",action="store_true",help="Include the independent two-hour RNA-seq study")
    args=ap.parse_args()
    main(args.source,args.out,args.confirmation)
