"""Held-drug screening after fixed-rank compression of the forecast RNA."""
import argparse
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

HERE = Path(__file__).resolve().parent
SCREEN = HERE.parents[1] / "2026-12-01-server-rollout/screen"
sys.path.insert(0, str(SCREEN))
from run import linear
from interaction import inclusion


def main(source_dir, out):
    data = np.load(source_dir / "functional.npz", allow_pickle=False)
    drug, cell, x, y = [data[k] for k in ("drug", "cell", "source", "rna")]
    activity = -data["log2fc"]
    names = {r["drug"]: r["SMILES"] for r in json.loads((source_dir / "chemistry.json").read_text())}
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    fp = np.array([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(names[d])) for d in drug], dtype=float)
    inputs = np.column_stack([x, fp @ np.random.default_rng(832).normal(size=(256, 8)) / 16])
    rows, archives = [], []
    for fold, held in enumerate(itertools.combinations(sorted(set(drug)), 3)):
        test = np.isin(drug, held)
        train = ~test
        forecast = linear(inputs[train], y[train], inputs[test])
        center = y[train].mean(0)
        eye = np.eye(len(center))
        # Query the affine readout on the coordinate basis to get its slope in RNA units.
        read = linear(y[train], activity[train, None], np.vstack([center, center + eye])).ravel()
        slope = read[1:] - read[0]
        direction = slope / np.linalg.norm(slope)
        centered = y[train] - center
        pcs = np.linalg.svd(centered, full_matrices=False)[2]
        orthogonal = centered - np.outer(centered @ direction, direction)
        tail = np.linalg.svd(orthogonal, full_matrices=False)[2][:7]
        protected = np.vstack([direction, tail])
        states = {"full": forecast}
        for k in (1, 8):
            for label, bank in (("pca", pcs), ("functional", protected)):
                basis = bank[:k]
                states[f"{label}{k}"] = center + ((forecast-center) @ basis.T) @ basis
        idx = {(c, d): i for i, (c, d) in enumerate(zip(cell[test], drug[test]))}
        candidates = np.array([[idx[c, d] for d in held] for c in sorted(set(cell[test]))
                               if all((c, d) in idx for d in held)])
        truth = activity[test][candidates] >= 1
        block = dict(fold=np.full(test.sum(), fold), rows=np.flatnonzero(test))
        for label, state in states.items():
            score = (state-center) @ slope + read[0]
            block[label] = score
            rec = dict(fold=fold, held=list(held), arm=label, groups=len(truth),
                       rna_rmse=float(np.sqrt(np.mean((state - y[test]) ** 2))),
                       random=float(truth.mean()))
            for k in (1, 2):
                choose = inclusion(score[candidates], k)
                rec[f"hit{k}"] = float((choose * truth).sum(1).mean())
                rec[f"distinct{k}"] = len(np.unique(choose, axis=0))
            if label.startswith("functional"):
                rec["score_error"] = float(np.max(np.abs(score - block["full"])))
                np.testing.assert_allclose(score, block["full"], rtol=0, atol=2e-10)
            rows.append(rec)
        archives.append(block)
    np.savez_compressed(out / "predictions.npz",
                        **{k: np.concatenate([b[k] for b in archives]) for k in archives[0]})
    summary = {a: {k: float(np.mean([r[k] for r in rows if r["arm"] == a]))
                   for k in ("hit1", "hit2", "rna_rmse", "random")} for a in states}
    (out / "results.json").write_text(json.dumps(dict(summary=summary, rows=rows),
                                      indent=2) + "\n", encoding="utf-8")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=SCREEN)
    p.add_argument("--out", type=Path, default=HERE)
    a = p.parse_args()
    main(a.data, a.out)
