"""Recover patient-grouped RNA and individual functional measurements from the archived author files."""
import os
import sys
from pathlib import Path

import numpy as np


def main():
    base = Path("/root/autodl-tmp")
    source = base / "lcw_chla_readout100_20261204"
    sys.path[:0] = [str(source), str(base / "lcw_stage2_direction100_20261204")]
    from pdo import read

    out = Path.cwd() / "PDO-input.npz"
    os.chdir(source)
    data, observations, _, _ = read()
    width = max(len(drug) for menu in observations for drug in menu)
    rep = np.full((len(observations), len(data.acts), width), np.nan)
    for i, menu in enumerate(observations):
        for j, drug in enumerate(menu):
            rep[i, j, :len(drug)] = drug
    np.testing.assert_allclose(np.nanmean(rep, axis=2), data.y)
    np.savez_compressed(out, ids=np.asarray(data.ids).astype(str),
                        stage=np.asarray(data.stage).astype(str), start=data.start,
                        mid=data.mid, rep=rep, actions=np.asarray(data.acts).astype(str))


if __name__ == "__main__":
    main()
