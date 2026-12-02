"""Build compact group RNA states from the archived GSE115943 raw 10x HDF5 files."""
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import h5py
import numpy as np
from scipy.sparse import csc_matrix

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parents[1]/"datatset/Waddington-OT/GSE115943_RAW.tar"


def main():
    rows=[]
    pattern=re.compile(r"(GSM\d+)_D(\d+(?:\.\d+)?)_(Dox|2i|serum)_(C1|C2)_gene_bc_mat.h5")
    with tarfile.open(SOURCE) as t:
        for member in t:
            match=pattern.fullmatch(member.name)
            if not match:
                continue
            gsm,day,condition,batch=match.groups()
            with h5py.File(io.BytesIO(t.extractfile(member).read())) as f:
                group=f["mm10"]
                counts=csc_matrix((group["data"][:].astype(float),group["indices"][:],group["indptr"][:]),
                                  shape=tuple(group["shape"][:]))
                genes=group["genes"].asstr()[:]
                depth=np.asarray(counts.sum(0)).ravel()
                keep=depth>=500
                assert keep.sum()>0
                scaled=counts[:,keep].multiply(1e4/depth[keep]).tocsc()
                scaled.data=np.log1p(scaled.data)
                if not rows:
                    assert (day,batch)==("0","C1")
                    var=np.asarray(scaled.power(2).mean(1)).ravel()-np.asarray(scaled.mean(1)).ravel()**2
                    select=np.argsort(-var,kind="stable")[:128]
                    names=genes[select]
                assert np.array_equal(genes[select],names)
                rows.append((gsm,float(day),condition,batch,int(keep.sum()),np.asarray(scaled[select].mean(1)).ravel()))
    ids,days,cond,batch,n,x=zip(*rows)
    out=ROOT/"wot.npz"
    np.savez_compressed(out,gsm=ids,days=days,condition=cond,batch=batch,n=n,x=x,gene=np.asarray(names,dtype=str))
    with SOURCE.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    receipt={"archive_sha256":digest,"panel_sha256":hashlib.sha256(out.read_bytes()).hexdigest(),
             "libraries":len(x),"cells":sum(n),"genes":len(names),"source":"https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115943",
             "range":{g:sorted({d for c,d in zip(cond,days) if c==g}) for g in sorted(set(cond))}}
    (ROOT/"wot_source.json").write_text(json.dumps(receipt,indent=2))
    print(receipt["libraries"],receipt["cells"],receipt["range"])


if __name__=="__main__":
    main()
