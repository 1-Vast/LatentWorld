"""Evaluate a fixed RNA interaction residual and cell-matched ranking."""
import itertools
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from threadpoolctl import threadpool_limits

from run import linear, tanimoto

HERE = Path(__file__).resolve().parent


def inclusion(scores, k):
    cutoff = np.sort(scores, axis=1)[:, -k, None]
    above = scores > cutoff + 1e-10
    tied = np.abs(scores - cutoff) <= 1e-10
    return above + tied * ((k - above.sum(1)) / tied.sum(1))[:, None]


def main():
    data = np.load(HERE / "functional.npz")
    source, rna, drug, cell = [data[key] for key in ("source", "rna", "drug", "cell")]
    activity = -data["log2fc"]
    smiles = {r["drug"]: r["SMILES"] for r in json.loads((HERE / "chemistry.json").read_text())}
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=256)
    fp = np.array([generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(smiles[d])) for d in drug], dtype=float)
    condition = fp @ np.random.default_rng(832).normal(size=(256, 8)) / 16
    inputs = np.column_stack([source, condition])
    structure = tanimoto(fp, fp)
    stored = []
    folds = []
    for fold, held in enumerate(itertools.combinations(sorted(set(drug)), 3)):
        test = np.isin(drug, held)
        train = ~test
        baseline = linear(inputs[train], rna[train], inputs)
        z = (source - source[train].mean(0)) / source[train].std(0).clip(min=.05)
        context = np.exp(-np.mean((z[:, None] - z[None, :])**2, axis=2) / 2)
        kernel = structure * context
        alpha = np.linalg.solve(kernel[np.ix_(train, train)] + np.eye(train.sum()), rna[train] - baseline[train])
        revised = baseline[test] + kernel[np.ix_(test, train)] @ alpha
        scores = linear(rna[train], activity[train, None], revised).ravel()
        ids = { (c, d): i for i, (c, d) in enumerate(zip(cell[test], drug[test])) }
        block = np.array([[ids[c, d] for d in held] for c in sorted(set(cell[test])) if all((c, d) in ids for d in held)])
        ranks = scores[block]
        hits = activity[test][block] >= 1
        record = dict(fold=fold, drugs=held, n_cells=len(block),
                      rna_rmse=float(np.sqrt(np.mean((revised - rna[test])**2))),
                      direct_rna_rmse=float(np.sqrt(np.mean((baseline[test] - rna[test])**2))))
        for k in (1, 2):
            weights = inclusion(ranks, k)
            record[f"hit{k}"] = float((weights * hits).sum(1).mean())
            record[f"rematched{k}"] = float(weights.mean(0) @ hits.mean(0))
            record[f"distinct_selection{k}"] = len(np.unique(weights, axis=0))
        folds.append(record)
        stored.append(dict(fold=np.full(test.sum(), fold), drug=drug[test], cell=cell[test],
                           score=scores, log2fc=data["log2fc"][test]))
    np.savez_compressed(HERE / "interaction.npz", **{k: np.concatenate([r[k] for r in stored]) for k in stored[0]})
    fields = ("hit1", "hit2", "rematched1", "rematched2", "rna_rmse", "direct_rna_rmse")
    summary = {k: float(np.mean([r[k] for r in folds])) for k in fields}
    for k in (1, 2):
        summary[f"folds_varying{k}"] = sum(r[f"distinct_selection{k}"] > 1 for r in folds)
    (HERE / "interaction.json").write_text(json.dumps(dict(summary=summary, folds=folds), indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
