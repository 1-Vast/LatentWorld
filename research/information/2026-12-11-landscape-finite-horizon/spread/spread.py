"""Test whether past reporter fluctuations improve a two-slot threshold forecast."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler


ORIGINAL = "1011010011110000101"
COMPLEMENT = "".join(str(1 - int(bit)) for bit in ORIGINAL)
PANELS = {
    "panel.npz": "b8c5746420dd1aebc3c1f069fe589df624faa2e1ec94e5aec35bf50c17b49e91",
    "complement-panel.npz": "f7ba3a7259a8363528c485402f7273677f47be6db0d9f94fb01d37709b47ba19",
}
DEFAULT_PANELS = (
    Path(__file__).resolve().parents[3] / "midpoint-state" / "2026-12-02-state-reuse" / "pulses"
)


def read_windows(path, repeats, view, schedule):
    """Return repeat, view, slot, arm, six past-only features, and observed outcome."""
    windows = []
    padded = np.zeros(181, dtype=int)
    padded[::10] = [int(bit) for bit in schedule]
    with np.load(path, allow_pickle=False) as panel:
        for repeat in repeats:
            time = panel[f"r{repeat}_time"]
            light = panel[f"r{repeat}_light"]
            reporter = panel[f"r{repeat}_y"].astype("float64")
            assert np.all(np.diff(time) == 1)
            start, = [
                i for i in range(11, len(time) - 199)
                if np.array_equal(light[i:i + 181], padded)
            ]
            for slot in range(18):
                t = start + slot * 10
                past = reporter[:, t - 11:t]
                available = np.isfinite(past).all(axis=1)
                past = past[available]
                if not len(past):
                    continue
                changes = np.diff(past, axis=1)
                deviations = changes - np.median(changes, axis=0)
                volatility = np.sqrt(np.mean(deviations**2, axis=1))
                high = volatility > np.median(volatility)
                level = past[:, -1]
                features = np.column_stack([
                    level, level - past[:, -5], level - past[:, -11],
                    np.log(volatility + 1e-5), np.full(len(past), light[t - 10]), high,
                ])
                future = reporter[available]
                outcome = future[:, t + 15:t + 18].mean(axis=1) - future[:, t + 11:t + 14].mean(axis=1)
                observed = np.isfinite(outcome)
                arm = 2 * light[t] + light[t + 10]
                info = np.column_stack([np.full(observed.sum(), value) for value in (repeat, view, slot, arm)])
                windows.append(np.column_stack([info, features[observed], outcome[observed]]))
    return np.vstack(windows)


def predict_mean(x, outcome, query):
    scaler = StandardScaler().fit(x)
    fit = Ridge(alpha=16).fit(scaler.transform(x), outcome)
    return fit.predict(scaler.transform(query))


def other_cells_high_probability(info, high):
    """Uniform nonself swaps within a repeat, field and slot, averaged exactly."""
    probability = np.empty(len(info))
    for slot in np.unique(info, axis=0):
        match = (info == slot).all(axis=1)
        count = match.sum()
        assert count > 1
        probability[match] = (high[match].sum() - high[match]) / (count - 1)
    return probability


def score_arm(train, test, threshold):
    features, target = train[:, 4:-1], train[:, -1]
    query, outcome = test[:, 4:-1], test[:, -1]
    high = features[:, -1].astype(int)
    query_high = query[:, -1].astype(int)
    out_of_fold = np.empty(len(train))
    for repeat in (1, 2, 3):
        seen = train[:, 0] != repeat
        out_of_fold[~seen] = predict_mean(features[seen], target[seen], features[~seen])

    residual = target - out_of_fold
    offsets = np.array([residual[high == group].mean() for group in (0, 1)])
    centered = residual - offsets[high]
    constant = np.sqrt(np.mean(centered**2))
    conditional = np.array([np.sqrt(np.mean(centered[high == group]**2)) for group in (0, 1)])
    mean = predict_mean(features, target, query) + offsets[query_high]
    square_error = (outcome - mean)**2

    def distribution_losses(spread):
        probability = ndtr((mean - threshold) / spread)
        brier = (probability - (outcome > threshold))**2
        log_loss = 0.5 * np.log(2 * np.pi * spread**2) + 0.5 * square_error / spread**2
        return np.column_stack([brier, log_loss])

    constant_loss = distribution_losses(constant)
    own_loss = distribution_losses(conditional[query_high])
    prob_high = other_cells_high_probability(test[:, :3], query_high)[:, None]
    swap_loss = (1 - prob_high) * distribution_losses(conditional[0]) + prob_high * distribution_losses(conditional[1])

    scaler = StandardScaler().fit(features)
    direct = LogisticRegression(C=1, max_iter=1000).fit(scaler.transform(features), target > threshold)
    direct_probability = direct.predict_proba(scaler.transform(query))[:, 1]
    direct_brier = (direct_probability - (outcome > threshold))**2
    brier = np.column_stack([constant_loss[:, 0], own_loss[:, 0], swap_loss[:, 0], direct_brier])
    log_loss = np.column_stack([constant_loss[:, 1], own_loss[:, 1], swap_loss[:, 1]])
    forecasts = np.column_stack([
        mean, np.full(len(test), constant), conditional[query_high],
        np.full(len(test), conditional[0]), np.full(len(test), conditional[1]),
        prob_high[:, 0], direct_probability,
    ])
    return brier, log_loss, square_error, forecasts


def summarize(test, scores):
    summary = {}
    repeats = []
    for repeat in (4, 5):
        fields = []
        for view in (0, 1):
            arms = []
            for arm in range(4):
                mask = (test[:, 0] == repeat) & (test[:, 1] == view) & (test[:, 3] == arm)
                slots = [scores[mask & (test[:, 2] == slot)].mean(axis=0) for slot in np.unique(test[mask, 2])]
                arms.append(np.mean(slots, axis=0))
            fields.append(np.mean(arms, axis=0))
            summary[f"{repeat}/{view}"] = fields[-1].tolist()
        repeats.append(np.mean(fields, axis=0))
        summary[str(repeat)] = repeats[-1].tolist()
    summary["macro"] = np.mean(repeats, axis=0).tolist()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=Path, default=DEFAULT_PANELS, help="directory holding the two source NPZ files")
    parser.add_argument("--predictions", type=Path, help="NPZ file for per-window held-out predictions")
    options = parser.parse_args()
    hashes = {name: hashlib.sha256((options.panels / name).read_bytes()).hexdigest() for name in PANELS}
    if hashes != PANELS:
        raise ValueError(f"Source panel hashes differ from the registered archive: {hashes}")
    train = read_windows(options.panels / "panel.npz", (1, 2, 3), 0, ORIGINAL)
    test = np.vstack([
        read_windows(options.panels / "panel.npz", (4, 5), 0, ORIGINAL),
        read_windows(options.panels / "complement-panel.npz", (4, 5), 1, COMPLEMENT),
    ])
    threshold = float(np.quantile(train[:, -1], 0.75))
    brier = np.empty((len(test), 4))
    log_loss = np.empty((len(test), 3))
    mean_square_error = np.empty(len(test))
    forecasts = np.empty((len(test), 7))
    for arm in range(4):
        match = test[:, 3] == arm
        brier[match], log_loss[match], mean_square_error[match], forecasts[match] = score_arm(
            train[train[:, 3] == arm], test[match], threshold)
    if options.predictions:
        np.savez_compressed(
            options.predictions, repeat_view_slot_arm=test[:, :4].astype(int),
            observed_change=test[:, -1], threshold=threshold, shared_mean=forecasts[:, 0],
            constant_spread=forecasts[:, 1], own_spread=forecasts[:, 2],
            swapped_low_spread=forecasts[:, 3], swapped_high_spread=forecasts[:, 4],
            swapped_high_weight=forecasts[:, 5], direct_probability=forecasts[:, 6],
        )
    counts = [[r, v, int(np.sum((test[:, 0] == r) & (test[:, 1] == v)))] for r in (4, 5) for v in (0, 1)]
    names = ["constant", "conditional", "swapped", "direct"]
    result = {
        "rows": [len(train), len(test)], "test_cells_windows_by_day_view": counts,
        "training_q75": threshold, "brier_order": names, "brier": summarize(test, brier),
        "gaussian_nll_order": names[:3], "gaussian_nll": summarize(test, log_loss),
        "shared_mean_RMSE": float(np.sqrt(summarize(test, mean_square_error)["macro"])),
        "hashes": hashes,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
