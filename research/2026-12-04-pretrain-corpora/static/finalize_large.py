"""Index the physical files after transfer, check every study against raw counts and emit receipt."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import h5py
import numpy as np

from indexed_training import open_archive


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--code", required=True)
    ap.add_argument("--wait", action="store_true")
    a=ap.parse_args()
    root=a.root.resolve()
    sys.path.insert(0,a.code)
    from src.world.data import Archive, audit_transfer
    specs=json.loads((root/"catalog/large-sources.json").read_text())
    while True:
        pending=[s["dataset_id"] for s in specs if not Path(s["path"]).is_file()]
        if not pending:
            break
        if not a.wait:
            raise FileNotFoundError(pending)
        time.sleep(45)
    static=root/"large/static"
    if not (static/"index.json").exists():
        subprocess.run([sys.executable,str(root/"scripts/build_index.py"),str(root/"catalog/large-sources.json"),
                        str(root/"catalog/genes.tsv"),str(static),"--suite","large"],check=True)
    archive=open_archive(static)
    temporal=Archive(root/"large/temporal/edges.npz","endpoint")
    audit_transfer(archive,temporal)
    entries=json.loads((static/"index.json").read_text())["assets"]
    result=[]
    offset=0
    for spec,item in zip(specs,entries,strict=True):
        path=Path(spec["path"])
        assert path.stat().st_size==spec["bytes"] and spec["dataset_id"]==item["dataset_id"]
        if spec["source_version"]=="1c88f927-bcbb-4bb1-9881-281842945a2d":
            h=hashlib.sha256()
            with path.open("rb") as src:
                for block in iter(lambda:src.read(8*1024*1024),b""):
                    h.update(block)
            digest=h.hexdigest()
            assert digest=="9ac3d9391bd6211f28454ddd1d7bff0706c286c0cacb909179dd0f9cde68275a"
        else:
            receipt=json.loads(path.with_suffix(".json").read_text())
            assert receipt["size"]==spec["bytes"] and receipt["cell_rows"]==item["source_rows"]
            digest=receipt["sha256"]
        maxerr=0.
        with np.load(static/item["index"]) as z,h5py.File(path) as f:
            cols=z["columns"]; measured=cols>=0; rna=z["rna_columns"]
            for i in (0,item["bags"]//2,item["bags"]-1):
                cell=z["cell_rows"][i,0]
                matrix=f[item["layer"]]
                begin,end=matrix["indptr"][cell:cell+2]
                dense=np.bincount(matrix["indices"][begin:end],matrix["data"][begin:end],
                                  minlength=item["source_genes"])
                truth=np.log1p(10000*dense[cols[measured]]/dense[rna].sum())
                actual=archive.data["source_x"][offset+i][0,measured]
                maxerr=max(maxerr,float(np.max(np.abs(truth-actual))))
            assert maxerr<2e-6
        result.append(dict(dataset=spec["dataset_id"],split=spec["split"],size=spec["bytes"],
                           sha256=digest,eligible_cells=item["cells"],donors=item["donors"],max_abs_error=maxerr))
        offset+=item["bags"]
    payload=sum(s["size"] for s in result)
    assert payload>=200_000_000_000
    receipt=dict(sources=result,unique_source_bytes=payload,training_source_bytes=sum(s["size"] for s in result if s["split"]=="train"),
                 split_cells=json.loads((static/"index.json").read_text())["split_cells"],native_transfer=True)
    path=root/"catalog/large_verification.json"
    temp=path.with_suffix(".part")
    temp.write_text(json.dumps(receipt,indent=2)+"\n")
    temp.replace(path)
    print("Final verification complete",payload,flush=True)


if __name__=="__main__":
    main()
