"""Check two complete runs fold by fold, including fitted parameters, selections and predictions."""
import argparse
import json
from pathlib import Path
import numpy as np

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ("first","other","out"):ap.add_argument(name,type=Path)
    args=ap.parse_args()
    folders=sorted(f.parent.relative_to(args.first) for f in args.first.glob("*/*/freeze.json"))
    assert folders and folders==sorted(f.parent.relative_to(args.other) for f in args.other.glob("*/*/freeze.json"))
    total=0; largest=0.; reports={}
    for fold in folders:
        a,b=args.first/fold,args.other/fold
        assert {f.name for f in a.iterdir() if f.is_file()}=={f.name for f in b.iterdir() if f.is_file()}
        for f in sorted(a.glob("*.json")):
            assert json.loads(f.read_text())==json.loads((b/f.name).read_text()),(fold,f.name)
        n=0
        for f in sorted(a.glob("*.npz")):
            with np.load(f,allow_pickle=False) as left,np.load(b/f.name,allow_pickle=False) as right:
                assert set(left.files)==set(right.files)
                for k in left.files:
                    x,y=left[k],right[k]
                    np.testing.assert_array_equal(x,y,err_msg=str((fold,f.name,k)))
                    if x.dtype.kind=="f" and np.isfinite(x).any():largest=max(largest,float(np.nanmax(np.abs(x-y))))
                    n+=1
        reports[str(fold)]=n;total+=n
    args.out.write_text(json.dumps(dict(folds=len(folders),arrays=total,max_difference=largest,by_fold=reports),indent=2)+"\n")
    print(len(folders),total,largest)
