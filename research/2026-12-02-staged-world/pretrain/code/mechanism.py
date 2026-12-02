"""Replay frozen source weights with the training-estimated shared progression."""

import json

import numpy as np
import torch
from sklearn.decomposition import PCA

from run import AE, ARMS, EXTERNAL, RANK, ROOT, SEEDS, digest, forecast_external, record_external, target_panel


def raw_factory(_):
    return (lambda v: v), (lambda v: v)


def pca_factory(train):
    model = PCA(n_components=min(RANK, len(train), train.shape[1]), svd_solver="full").fit(train)
    return model.transform, model.inverse_transform


def with_checkpoints(snapshot, dim, name):
    for seed in SEEDS:
        model = AE(dim)
        state = {key: torch.from_numpy(snapshot[f"{name}_{seed}_{key}"]) for key in model.state_dict()}
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        yield lambda _, model=model: (model.encode, model.decode)


def main():
    out = ROOT / "evidence"
    weights = out / "pbmc_transfer-frozen-rna.npz"
    with np.load(ROOT / "data" / "pbmc_transfer.npz") as p:
        genes = p["gene"]
    result = {"source_weights_sha256": digest(weights, "sha256"), "datasets": {}, "outputs": {}}
    with np.load(weights, allow_pickle=False) as cp:
        for dataset, path in EXTERNAL.items():
            y, train, test, group = target_panel(path, genes, dataset)
            scores, arrays = {}, {}
            controls = {"full_rna_ridge": [raw_factory], "target_rna_pca": [pca_factory]}
            controls.update({k[0]: list(with_checkpoints(cp, len(genes), k[0])) for k in ARMS})
            for label, factories in controls.items():
                runs = [forecast_external(y, train, test, group, factory, shared_shift=True)
                        for factory in factories]
                opt = [[r[1] for r in runs], float(np.mean([r[2] for r in runs]))]
                record_external(label, y, test, group, np.mean([r[0] for r in runs], 0), opt, scores, arrays)
            result["datasets"][dataset] = scores
            target = out / f"aligned-shift-{dataset}.npz"
            np.savez_compressed(target, **arrays)
            result["outputs"][target.name] = digest(target, "sha256")
    (out / "aligned-shift.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
