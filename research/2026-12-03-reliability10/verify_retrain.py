"""Compare every array and selection from two independent executions of the protocol."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "replay", "out"):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    counts = dict(folds=0, npz_files=0, arrays=0, json_files=0)
    source_hashes = {}
    max_error = 0.
    for variant in ("runs", "runs-hash"):
        first = args.original/variant
        second = args.replay/variant
        names = sorted(p.relative_to(first) for p in first.rglob("*") if p.is_file())
        assert names == sorted(p.relative_to(second) for p in second.rglob("*") if p.is_file())
        for name in names:
            a, b = first/name, second/name
            if name.suffix == ".json":
                assert json.loads(a.read_text()) == json.loads(b.read_text()), name
                counts["json_files"] += 1
                if name.name == "freeze.json":
                    counts["folds"] += 1
                    source_hashes[str(Path(variant)/name)] = hashlib.sha256(a.read_bytes()).hexdigest()
            elif name.suffix == ".npz":
                with np.load(a) as left, np.load(b) as right:
                    assert set(left.files)==set(right.files), name
                    for k in left.files:
                        x,y=left[k],right[k]
                        np.testing.assert_array_equal(x,y,err_msg=f"{name}/{k}")
                        if x.dtype.kind=="f" and np.isfinite(x).any():
                            max_error=max(max_error,float(np.nanmax(np.abs(x-y))))
                        counts["arrays"]+=1
                counts["npz_files"]+=1
    args.out.write_text(json.dumps(dict(verified=counts,max_absolute_float_difference=max_error,
        freeze_sha256=source_hashes),indent=2)+"\n")
    print(counts, max_error)
if __name__=="__main__":
    main()
