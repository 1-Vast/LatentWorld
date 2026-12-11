"""Pack the two original identity-matched panels on the authorized host."""

import json
from pathlib import Path
import sys

import numpy as np

from source_archive import panels


def prepare(folder):
    for name, ids, tags, x, reps, meta in panels():
        assert x.shape[:2] == (len(ids), len(tags)+1)
        assert reps.shape[:2] == (len(ids), len(tags))
        assert np.isfinite(x).all() and np.isfinite(reps).all()
        np.savez_compressed(folder/f"{name}.npz", lineages=np.array(ids,dtype=str), stages=tags,
                            rna=x, replicates=reps, actions=np.array(meta["actions"],dtype=str))
        (folder/f"{name}.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
