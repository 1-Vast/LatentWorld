"""Fit and freeze 20 development proposals per LARRY split, then score held-out clones."""

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from baselines import fit_predict
from dynamics import DEFAULT, PROPOSALS, fit_model


SEED = 1729
MIN_GAIN = 0.0001
FOLD_HASH_PREFIX = "lcw-predictive-branches-v1/"


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired_rows(count):
    return (count[:, [0, 3, 4]] > 0).all(axis=1)


def define_splits(old, panel):
    for key in ("clone", "count", "arms"):
        np.testing.assert_array_equal(old[key], panel[key], err_msg=f"Panel changed {key}")
    if len(np.unique(panel["clone"])) != len(panel["clone"]):
        raise ValueError("Each row must identify a different clone")
    paired = paired_rows(panel["count"])
    complete = (panel["count"] > 0).all(axis=1)
    historical = old["split"]
    splits = {
        "historical": (historical == "train", historical == "dev", (historical == "test") & paired)
    }
    fold = np.full(len(paired), -1, dtype=int)
    for has_middle in (False, True):
        rows = np.flatnonzero(paired & (complete == has_middle))
        ordered = sorted(rows, key=lambda row: hashlib.sha256(
            f"{FOLD_HASH_PREFIX}{panel['clone'][row]}".encode("utf-8")
        ).digest())
        fold[ordered] = np.arange(len(ordered)) % 4
    for index in range(4):
        dev, test = fold == (index + 1) % 4, fold == index
        splits[f"oof{index}"] = (~(dev | test), dev, test)
    for tag, (train, dev, test) in splits.items():
        if not (np.any(train & paired) and np.any(dev & paired) and np.any(test)):
            raise ValueError(f"{tag} needs training, development, and test pairs")
    return splits, fold


def array(tensor):
    return tensor.detach().cpu().numpy().astype(np.float64)


def contrast(arms):
    return arms[..., 0, :] - arms[..., 1, :]


def truth_for(x, rows):
    return contrast(np.asarray(x[rows, 3:5], dtype=np.float64))


def metrics(prediction, truth):
    if len(truth) == 0:
        return dict(rmse=None, centered=None, objective=None)
    error = prediction - truth
    rmse = float(np.sqrt(np.mean(error**2, axis=-1)).mean())
    centered = float(np.sqrt(np.mean((error - error.mean(axis=0))**2)))
    return dict(rmse=rmse, centered=centered, objective=0.5 * (rmse + centered))


def finish_from(model, middle):
    return np.stack([
        array(model.decode(model.step(state, arm, 1), 3 + arm))
        for arm, state in enumerate(middle)
    ], axis=-2)


def open_states(model, x0):
    start = model.encode(x0, 0)
    return start, [model.step(start, arm, 0) for arm in range(2)]


def select(tag, panel, train, dev, out):
    x, count = panel["x"], panel["count"]
    rows = np.flatnonzero(dev & paired_rows(count))
    xtrain = torch.as_tensor(x[train], dtype=torch.float32)
    ntrain = torch.as_tensor(count[train], dtype=torch.float32)
    xdev = torch.as_tensor(x[rows, 0], dtype=torch.float32)
    truth = truth_for(x, rows)
    candidate_dir = out / "candidates" / tag
    candidate_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_round = None
    best_model, best_config, best_metrics = None, None, None
    initial_model = None
    for round_id, (name, patch) in enumerate([("initial", DEFAULT), *PROPOSALS]):
        parent_round = best_round
        config = deepcopy({**(best_config or {}), **patch})
        model = fit_model(xtrain, ntrain, deepcopy(config), seed=SEED).eval()
        if round_id == 0:
            initial_model = model
        with torch.inference_mode():
            _, middle = open_states(model, xdev)
            arms = finish_from(model, middle)
        prediction = contrast(arms)
        if not np.isfinite(prediction).all():
            raise ValueError(f"{tag} round {round_id} produced non-finite development predictions")
        score = metrics(prediction, truth)
        gain = None if best_metrics is None else best_metrics["objective"] - score["objective"]
        accepted = gain is None or gain >= MIN_GAIN
        weights = candidate_dir / f"round-{round_id:02d}.pt"
        development = candidate_dir / f"round-{round_id:02d}-development.npz"
        torch.save(dict(state_dict=model.state_dict(), config=config, seed=SEED), weights)
        np.savez_compressed(development, row=rows, truth=truth, pred=prediction, arms=arms)
        record = dict(round=round_id, proposal=name, parent_round=parent_round, config=config,
                      patch=patch, metrics=score, gain=gain, accepted=accepted,
                      weights=weights.relative_to(out).as_posix(), weights_sha256=sha256(weights),
                      development=development.relative_to(out).as_posix(),
                      development_sha256=sha256(development))
        history.append(record)
        if accepted:
            best_round, best_model, best_config, best_metrics = round_id, model, config, score
        write_json(candidate_dir / "development.json", dict(selected_round=best_round, rounds=history))
        print(json.dumps(dict(panel=tag, round=round_id, proposal=name, objective=score["objective"],
                              accepted=accepted, selected_round=best_round)), flush=True)
    return (best_model, initial_model), dict(selected_round=best_round, rounds=history)


def replacement_grid(value):
    """Each row is a recipient, each column is a donor of the whole state pair."""
    return np.broadcast_to(value[None], (len(value), *value.shape))


@torch.inference_mode()
def held_out_predictions(model, x, count, rows):
    full = (count[rows] > 0).all(axis=1)
    x0 = torch.as_tensor(x[rows, 0], dtype=torch.float32)
    start, middle = open_states(model, x0)
    mid_rna = [model.decode(state, 1 + arm) for arm, state in enumerate(middle)]
    arms = finish_from(model, middle)
    pred = contrast(arms)
    mid = np.stack([array(rna) for rna in mid_rna], axis=1)
    reencoded_arms = finish_from(model, [model.encode(rna, 1 + arm) for arm, rna in enumerate(mid_rna)])

    # Replay every donor's D4 displacement from each recipient's actual D2 state.
    differences = start[:, None] - start[None, :]
    anchored = [(differences + state[None, :]).flatten(0, 1) for state in middle]
    anchor_swap = contrast(finish_from(model, anchored)).reshape(len(rows), len(rows), x.shape[-1])
    diagonal = np.arange(len(rows))
    anchor_swap[diagonal, diagonal] = pred

    observed_mid = torch.as_tensor(x[rows[full], 1:3], dtype=torch.float32)
    restart_arms = finish_from(model, [
        model.encode(observed_mid[:, arm], 1 + arm) for arm in range(2)
    ]) if np.any(full) else np.empty((0, 2, x.shape[-1]))
    restart = contrast(restart_arms)

    # The second step reads only the supplied state and arm, so replacing the
    # whole pair yields the donor's two endpoints for every recipient.
    return dict(
        row=rows, full=full, complete_positions=np.flatnonzero(full), truth=truth_for(x, rows),
        pred=pred, arms=arms, mid=mid, swap=replacement_grid(pred), anchor_swap=anchor_swap,
        reencoded=contrast(reencoded_arms), reencoded_arms=reencoded_arms,
        restart=restart, restart_arms=restart_arms, restart_swap=replacement_grid(restart),
    )


def evaluate(tag, panel, split, fitted, out):
    x, count = panel["x"], panel["count"]
    train, dev, test = split
    rows = np.flatnonzero(test)
    model, initial_model = fitted
    saved = held_out_predictions(model, x, count, rows)
    initial = saved if model is initial_model else held_out_predictions(initial_model, x, count, rows)
    baselines = fit_predict(x, count, train, dev, test)
    np.savez_compressed(out / f"{tag}.npz", **saved, train=train, dev=dev, initial=initial["pred"],
                        **{f"initial_{name}": initial[name] for name in (
                            "arms", "mid", "swap", "anchor_swap", "reencoded", "reencoded_arms",
                            "restart", "restart_arms", "restart_swap",
                        )},
                        **{f"base_{name}": value for name, value in baselines.items()})

    truth, full = saved["truth"], saved["full"]
    predictions = {"open": saved["pred"], "initial": initial["pred"], **baselines}
    models = {name: metrics(value, truth) for name, value in predictions.items()}
    complete = {name: metrics(value[full], truth[full]) for name, value in predictions.items()}
    complete["restart"] = metrics(saved["restart"], truth[full])
    complete["initial_restart"] = metrics(initial["restart"], truth[full])
    reencoded = metrics(saved["reencoded"], truth)
    arm_errors = np.sqrt(np.mean((saved["arms"] - x[rows, 3:5])**2, axis=-1))
    d4_error = (saved["mid"][full] - x[rows[full], 1:3])
    d4_rmse = float(np.sqrt(np.mean(d4_error**2, axis=-1)).mean()) if np.any(full) else None
    return dict(models=models, complete_models=complete, reencoded=reencoded,
                d4_arms_rmse=d4_rmse, d6_arm_rmse=arm_errors.mean(axis=0).tolist(),
                evaluation_clones=len(rows), complete_clones=int(full.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len(PROPOSALS) != 20:
        raise ValueError("The frozen protocol requires twenty proposals")
    torch.set_num_threads(1)
    old, fresh = load(args.historical), load(args.panel)
    splits, fold = define_splits(old, fresh)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out / "splits.npz", clone=fresh["clone"], oof_fold=fold,
                        **{f"{tag}_{role}": mask for tag, masks in splits.items()
                           for role, mask in zip(("train", "dev", "test"), masks)})
    split_hash = sha256(args.out / "splits.npz")
    write_json(args.out / "splits.json", dict(
        historical_sha256=sha256(args.historical), oof_sha256=sha256(args.panel),
        fold_hash_prefix=FOLD_HASH_PREFIX, splits_sha256=split_hash,
    ))

    panels = {tag: old if tag == "historical" else fresh for tag in splits}
    fitted, history = {}, {}
    for tag, (train, dev, _) in splits.items():
        fitted[tag], history[tag] = select(tag, panels[tag], train, dev, args.out)
    write_json(args.out / "freeze.json", dict(seed=SEED, min_gain=MIN_GAIN,
                                             splits_sha256=split_hash, panels=history))
    scored = {tag: evaluate(tag, panels[tag], split, fitted[tag], args.out)
              for tag, split in splits.items()}
    write_json(args.out / "scores.json", dict(panels=scored))


if __name__ == "__main__":
    main()
