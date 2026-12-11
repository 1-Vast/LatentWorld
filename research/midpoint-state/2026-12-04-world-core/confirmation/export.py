"""Persist fold-specific structured transfer and encoder with the locked configuration."""
import json
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import hspc


def export(root):
    original_part, original_transfer = hspc.partition,hspc.Transfer
    packs = []
    def partition(*args,**kwargs):
        state, ref, anchors = original_part(*args,**kwargs)
        packs.append({"partition":anchors,"reference":ref,"steps":[]})
        return state,ref,anchors
    def transfer(*args,**kwargs):
        fit = original_transfer(*args,**kwargs)
        packs[-1]["steps"].append(fit)
        return fit
    with TemporaryDirectory(dir=root) as work, patch.object(hspc,"partition",partition), patch.object(hspc,"Transfer",transfer):
        hspc.execute(root/"config.json",Path(work))
        with np.load(root/"pred.npz") as original, np.load(Path(work)/"pred.npz") as new:
            checks = [np.array_equal(original[k],new[k]) for k in original.files]
            assert all(checks)
            for pack, donor in zip(packs,original["donors"]):
                pack.update(donor=str(donor),genes=original["genes"],order=["direct","identity","permuted","first","second"])
    with (root/"weights.pkl").open("wb") as f:
        pickle.dump(packs,f)
    with (root/"weights.pkl").open("rb") as f:
        reloaded = pickle.load(f)
    assert all(np.array_equal(a.t,b.t) for pack1,pack2 in zip(packs,reloaded)
               for a,b in zip(pack1["steps"],pack2["steps"]))
    (root/"weights-check.json").write_text(json.dumps({"loaded":len(reloaded),"identical_arrays":len(checks)},indent=2))


if __name__=="__main__":
    export(Path(__file__).resolve().parent)
