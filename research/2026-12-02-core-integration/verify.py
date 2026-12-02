"""Check the public compact training and source-only prediction commands against the frozen run."""
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE / "architecture"))
from compare import PANEL, panels


def run(*args):
    settings = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", str(ROOT / "main.py"), *map(str, args)],
                   check=True, env=settings, cwd=ROOT, stdout=subprocess.DEVNULL)


def verify():
    studies = panels()
    with np.load(PANEL) as raw:
        genes = raw["genes"]
    with TemporaryDirectory() as tmp, np.load(HERE / "architecture/predictions.npz") as reference:
        temp = Path(tmp)
        for study, data in studies.items():
            x = data["x"].numpy()
            test = data["split"] == "test"
            np.savez(temp / "fit.npz", histories=x[data["split"] == "train"],
                     feature_names=genes, elapsed_hours=data["hours"].numpy())
            np.savez(temp / "origin.npz", initial=x[test, 0], feature_names=genes,
                     elapsed_hours=data["hours"].numpy())
            run("fit-compact", "--data", temp / "fit.npz", "--out", temp / "model.pt", "--seed", 19)
            run("predict-compact", "--checkpoint", temp / "model.pt", "--data", temp / "origin.npz",
                "--out", temp / "pred.npz")
            with np.load(temp / "pred.npz") as f:
                np.testing.assert_array_equal(genes, f["feature_names"])
                delta = np.abs(f["expression_mean"] - reference[f"{study}_r10_19_open"]).max()
                assert delta < 2e-5, (study, delta)
                print(f"{study}: {sum(test)} held-out histories, maximum absolute CLI replay difference {delta:.3g}")


if __name__ == "__main__":
    verify()
