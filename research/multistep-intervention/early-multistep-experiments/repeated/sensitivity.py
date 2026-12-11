"""Post-hoc B2 comparisons using common starts and horizon-matched baselines."""
import json

import numpy as np

from run import DAYS, HERE, TEST, TRAIN, direct_features, fit, observed, simulate


def horizon_features(data, duration, day):
    initial_growth = data[duration][1] - data[duration][0]
    base = direct_features(day, duration, len(initial_growth))
    return np.column_stack((base, base * initial_growth[:, None]))


def main():
    data, _ = observed()
    starts = np.concatenate([data[n][:2] for n in TEST], axis=1)
    common = dict(data)
    for n in TEST:
        # Only open-loop outputs are read here. No observed post-start values are supplied.
        common[n] = np.vstack((starts, np.zeros((DAYS, starts.shape[1]))))
    pred, _ = simulate(common, "history")
    contrast = pred[4]["open"][-1] - pred[2]["open"][-1]

    design, targets = [], []
    for n in TRAIN:
        for day in range(1, DAYS + 1):
            design.append(horizon_features(data, n, day))
            targets.append(data[n][day + 1])
    direct = fit(np.vstack(design), np.concatenate(targets))
    predictions = {"direct_with_initial_growth": {}, "duration_interpolation": {}}
    for n in TEST:
        predictions["direct_with_initial_growth"][n] = horizon_features(data, n, DAYS) @ direct
        neighbors = [data[k][-1].mean() for k in (n - 1, n + 1)]
        predictions["duration_interpolation"][n] = np.full_like(data[n][-1], np.mean(neighbors))
    result = {"common_start_b2_open": {"starts": len(contrast), "mean": contrast.mean(),
              "min": contrast.min(), "max": contrast.max(), "per_start": contrast.tolist()}}
    for name, outputs in predictions.items():
        result[name] = {
            "final_rmse": {n: np.sqrt(np.mean((outputs[n] - data[n][-1]) ** 2)) for n in TEST},
            "mean_difference_4_minus_2": outputs[4].mean() - outputs[2].mean(),
        }
    (HERE / "sensitivity.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
