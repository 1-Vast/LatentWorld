"""Disentangle donor identity from the observed culture at the day-7 cut."""
import json
from pathlib import Path

import numpy as np

from aliquot import ridge
from atlas_forecast import rank8

OUT = Path("runs") / "cardiac"
PENALTIES = (.01, .1, 1., 10.)


def mean_mse(est, actual):
    return float(np.mean((est - actual) ** 2))


def fit_primary(samples, covariance, n_input, train, half, target_start):
    stage_mean = samples[train].mean(axis=(0, 3), keepdims=True)
    centered = samples - stage_mean
    known = centered[:, :, :, half, :n_input]
    scale = np.maximum(np.std(known[train].reshape(-1, n_input), axis=0), .1)
    x = known / scale
    basis = rank8(covariance / np.outer(scale, scale))
    z = x @ basis
    score = centered[:, :, :, 1 - half, n_input:]
    train_z, train_y = z[train].reshape(-1, 8), score[train].reshape(-1, score.shape[-1])
    reader = ridge(train_z, train_y, np.full(len(train_z), 1 / len(train_z)), .02)
    z0, z1 = z[train, :, :-1], z[train, :, 1:]
    decay = np.clip(np.sum(z0*z1, axis=(0, 1, 2)) / np.maximum(np.sum(z0**2, axis=(0, 1, 2)), 1e-12), .0001, 1)
    prior = z[:, target_start, 0] * decay
    op = decay[:, None] * reader
    predicted = prior @ op
    actual, cut = score[:, target_start, 2], score[:, target_start, 1]
    correction = (z[:, target_start, 1] - prior) @ op
    c, r = correction[train], (actual-predicted)[train]
    gain = float(np.clip(np.sum(c*r) / max(np.sum(c**2), 1e-12), 0, 1))
    return x, z, prior, op, predicted, actual, cut, gain, reader


def fit_direct(samples, covariance, n_input, batch, held, half, values, label, train, target_start):
    def feature(x, z):
        a = x if label.startswith("raw") else z
        return a[:, target_start, 1] if label.endswith("cut") else np.c_[a[:, target_start, 0], a[:, target_start, 1]]

    validation = {l: [] for l in PENALTIES}
    for val_batch in sorted(set(batch[train])):
        dev, val = train & (batch != val_batch), batch == val_batch
        x, z, _, _, _, target, _, _, _ = fit_primary(samples, covariance, n_input, dev, half, target_start)
        f = feature(x, z)
        for l in PENALTIES:
            coef = ridge(f[dev], target[dev], np.full(dev.sum(), 1 / dev.sum()), l)
            validation[l].append(mean_mse(f[val] @ coef, target[val]))
    lam = min(PENALTIES, key=lambda l: np.mean(validation[l]))
    x, z, _, _, _, target, _, _, _ = values
    f = feature(x, z)
    coef = ridge(f[train], target[train], np.full(train.sum(), 1 / train.sum()), lam)
    return f[held] @ coef, lam


def run_fold(samples, covariance, n_input, batch, held_batch, half, target_start):
    held, train = batch == held_batch, batch != held_batch
    values = fit_primary(samples, covariance, n_input, train, half, target_start)
    x, z, prior, op, open_, actual, cut, gain, reader = values
    ids = np.flatnonzero(held)
    prior, open_, actual, cut = (a[held] for a in (prior, open_, actual, cut))
    other_start, other_cut = 1-target_start, 2-2*target_start
    cut_probes = {"own": z[held, target_start, 1], "alternate": z[held, other_start, other_cut]}
    pred = {"open": open_, "stage_mean": np.zeros_like(open_)}
    pred_cuts = {"open": prior @ reader}
    wrong_predictions = {}
    for label, probe in cut_probes.items():
        updated = prior + gain * (probe - prior)
        pred[label] = updated @ op
        pred_cuts[label] = updated @ reader
        wrong_predictions[label] = (prior[:, None] + gain * (probe[None] - prior[:, None])) @ op
        np.testing.assert_allclose(wrong_predictions[label][np.arange(len(ids)), np.arange(len(ids))], pred[label])
    pred["own_restart"] = cut_probes["own"] @ op
    pred["alternate_restart"] = cut_probes["alternate"] @ op
    direct_penalties = {}
    for label in ("raw_cut", "raw_both", "latent_both"):
        pred[label], direct_penalties[label] = fit_direct(samples, covariance, n_input, batch, held, half, values, label, train, target_start)
    diag = ~np.eye(len(ids), dtype=bool)
    effects = {}
    for label, all_pair in wrong_predictions.items():
        correct = mean_mse(pred[label], actual)
        wrong = float(np.mean(np.mean((all_pair - actual[:, None]) ** 2, axis=2)[diag]))
        effects[label] = dict(correct_mse=correct, wrong_mse=wrong, donor_matching_gain_mse=wrong-correct)
    result = dict(
        n=len(ids), gain=gain, direct_penalties=direct_penalties,
        endpoint_mse={name: mean_mse(p, actual) for name, p in pred.items()},
        individual_endpoint_mse={name: mean_mse(p-p.mean(0), actual-actual.mean(0)) for name, p in pred.items()},
        predicted_change_mse={name: mean_mse(pred[name]-p, actual-cut) for name, p in pred_cuts.items()},
        cut_mse={name: mean_mse(p, cut) for name, p in pred_cuts.items()},
        matching=effects,
        culture_specific_gain_mse=effects["own"]["donor_matching_gain_mse"]-effects["alternate"]["donor_matching_gain_mse"],
    )
    artifact = dict(ids=ids, actual=actual, cut=cut, gain=gain, prior=prior, operator=op, reader=reader,
                    **{"pred_"+name:v for name,v in pred.items()},
                    **{"wrong_"+name:v for name,v in wrong_predictions.items()},
                    **{"cut_"+name:v for name,v in pred_cuts.items()})
    return result, artifact


def main():
    with np.load(OUT / "aliquots.npz") as data:
        samples, covariance, batch = (data[k] for k in ("samples", "covariance", "batch"))
    scores = {}
    for start in (1, 0):
        for held in sorted(set(batch)):
            for half in (0, 1):
                key = f"start{start+1}_batch{held}_half{half}"
                scores[key], artifacts = run_fold(samples, covariance, len(covariance), batch, held, half, start)
                np.savez_compressed(OUT / (key+".npz"), **artifacts)
    (OUT / "scores.json").write_text(json.dumps(scores, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
