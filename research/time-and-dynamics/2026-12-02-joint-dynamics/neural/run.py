"""Compare paired and unpaired population supervision of the same Cuomo world."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parents[1] / "2026-12-01-predictive-state"
sys.path.insert(0, str(PREVIOUS))
from train import N, UPDATES, advance, fit_ridge, score, source, tensor, world


def stage_marginal(target):
    # Sorting before summing makes this summary bitwise invariant to group order.
    return target.double().sort(dim=0).values.mean(dim=0).float()


def keyed_hash(state):
    digest = hashlib.sha256()
    for name, value in state.items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def path_loss(prediction, marginal, anchors):
    group_mean = prediction.mean(dim=1)
    group_sd = prediction.std(dim=1, unbiased=False)
    loss = F.mse_loss(group_mean.mean(0), marginal[0]) + 0.2 * F.mse_loss(group_sd.mean(0), marginal[1])
    if anchors is None:
        return loss
    positions, pairs = anchors
    paired = F.mse_loss(group_mean[positions], pairs[:, 0]) + 0.2 * F.mse_loss(group_sd[positions], pairs[:, 1])
    return 0.5 * (loss + paired)


def fit(seed, pools, marginals, anchors):
    torch.manual_seed(seed)
    model = world()
    initial_hash = keyed_hash(model.state_dict())
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=0.002)
    noise_rng = torch.Generator().manual_seed(988 + seed)
    with torch.no_grad():
        start, middle = [model.observe(source(values)) for values in pools]
    trace = []
    for update in range(UPDATES):
        n0, n1 = [torch.randn(1, N, N + 1, generator=noise_rng) for _ in range(2)]
        future = advance(model, start, 0, n0)
        predicted = (model.readout(future),
                     model.readout(advance(model, middle, 1, n1)),
                     model.readout(advance(model, future, 1, n1)))
        loss = sum(path_loss(p, m, a) for p, m, a in zip(predicted, marginals, anchors)) / 3
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if update in (0, UPDATES - 1):
            trace.append(float(loss.detach()))
    return model.eval(), trace, initial_hash


@torch.no_grad()
def predict(model, d0):
    rng = torch.Generator().manual_seed(9422)
    state = model.observe(source(d0))
    for stage in (0, 1):
        noise = torch.randn(1, N, N + 1, generator=rng)
        state = advance(model, state, stage, noise)
    return model.readout(state)


def run(seed):
    data = np.load(PREVIOUS / "panel.npz", allow_pickle=False)
    train = np.flatnonzero(data["labels"] == "train")
    test = np.flatnonzero(data["labels"] == "test")
    assert (len(train), len(test)) == (59, 18)
    blocks = data["unit"][test]
    train_draws = tensor(data["draws"][train, :2])
    center = train_draws[:, 0].mean(dim=(0, 1))
    d1_order = np.random.default_rng(1081).permutation(len(train))
    pools = train_draws[:, 0] - center, train_draws[d1_order, 1] - center
    targets = torch.stack((tensor(data["means"][train, 1:]) - center,
                           tensor(data["stds"][train, 1:])), dim=2)
    d1_marginal, d2_marginal = stage_marginal(targets)
    marginals = (d1_marginal, d2_marginal, d2_marginal)
    for stage in range(2):
        order = np.random.default_rng(568 + stage).permutation(len(train))
        assert torch.equal(stage_marginal(targets[order, stage]), marginals[stage])

    anchor_order = np.random.default_rng(832).permutation(len(train))
    arms = {"unpaired": 0, "anchor25": 15, "paired": len(train)}
    results = {}
    test_d0 = tensor(data["draws"][test, 0]) - center
    predictions = {"test_panel_rows": test}
    for arm, count in arms.items():
        given = np.sort(anchor_order[:count])
        # Only disclosed identities and their future observations reach fit().
        anchors = (None, None, None)
        if count:
            anchors = ((given, targets[given, 0]), (np.argsort(d1_order)[given], targets[given, 1]),
                       (given, targets[given, 1]))
        model, trace, initial_hash = fit(seed, pools, marginals, anchors)
        predictions[arm] = (predict(model, test_d0) + center).numpy()
        results[arm] = {"open_anchor_panel_rows": train[given].tolist(), "train_loss_first_last": trace,
                        "initial_state_sha256": initial_hash}
    assert len({arm["initial_state_sha256"] for arm in results.values()}) == 1

    # Held-out D2 is opened only after the three predictions are complete.
    test_mean, test_sd = tensor(data["means"][test, 2]), tensor(data["stds"][test, 2])
    test_cells = tensor(data["draws"][test, 2])
    for arm in arms:
        unit_scores = score(tensor(predictions[arm]), test_mean, test_sd, test_cells, blocks)
        results[arm]["units"] = unit_scores
        results[arm]["macro"] = {key: np.mean([u[key] for u in unit_scores.values()]).item()
                                 for key in ("rmse", "std_rmse", "energy")}
    centered_means = {"persistence": test_d0.mean(1), "stage_mean": d2_marginal[0].expand(len(test), -1),
                      "paired_direct_ridge": fit_ridge(pools[0].mean(1), targets[:, 1, 0])(test_d0.mean(1))}
    baseline = {}
    for name, mean in centered_means.items():
        baseline[name] = {str(unit): float((mean[blocks == unit] + center - test_mean[blocks == unit]).square().mean().sqrt())
                          for unit in np.unique(blocks)}
    record = dict(seed=seed, updates=UPDATES, n_train=len(train), n_test=len(test),
                  pair_count=arms, target_permutation_invariant=True, test_input="D0", arms=results,
                  baselines_by_unit=baseline, panel_sha256=hashlib.sha256((PREVIOUS / "panel.npz").read_bytes()).hexdigest())
    np.savez_compressed(HERE / f"predictions-{seed}.npz", **predictions)
    (HERE / f"fit-{seed}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(seed, {arm: values["macro"] for arm, values in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int, choices=(7, 17, 29))
    torch.set_num_threads(1)
    run(parser.parse_args().seed)
