"""Test reset versus calendar age on actual A204 and MCF7 schedules."""

import argparse
import itertools
import json
from pathlib import Path
import os

import numpy as np
from scipy.io import loadmat

from a204 import load_panel


PHASE_END = 7.0


def phase(t):
    values = np.asarray(t, dtype=float)
    return np.stack([np.minimum(values, PHASE_END), np.maximum(values - PHASE_END, 0)], axis=-1)


def pure_fit(t, y):
    lag = np.asarray(t) - t[0]
    parts = phase(t) - phase(t[0])
    stationary = np.linalg.lstsq(lag[:, None], y - y[0], rcond=None)[0]
    adaptive = np.linalg.lstsq(parts, y - y[0], rcond=None)[0]
    return np.repeat(stationary, 2), adaptive


def expected(rate, start, length):
    return (phase(start + length) - phase(start)) @ rate


def rmse(error):
    return float(np.sqrt(np.mean(error ** 2)))


def a204_sweep():
    days, raw = load_panel()
    names = sorted({a for a, _ in raw})
    real = np.array([[np.log(np.asarray(raw[a, b], dtype=float)) for b in names] for a in names])
    pure = {a: pure_fit(days, real[i, i]) for i, a in enumerate(names)}
    change = real[:, :, 5:] - real[:, :, 4, None]
    cuts = real[:, 0, 4]
    assert np.allclose(real[:, :, 4], cuts[:, None])
    predictions = {}
    open_abs = {}
    retained = days[5:] - days[4]
    for mode, i, restart in (("stationary", 0, False), ("phase_calendar", 1, False),
                             ("phase_reset", 1, True)):
        pred = np.array([[expected(pure[b][i], 0 if restart and a != b else 14, retained) for b in names]
                         for a in names])
        predictions[mode] = pred
        prefix = np.array([real[i, i, 0] + expected(pure[a][0 if mode == "stationary" else 1], days[0], 13.)
                           for i, a in enumerate(names)])
        open_abs[mode] = prefix[:, None, None] + pred
    predictions["pure_calendar"] = np.broadcast_to(
        np.stack([real[i, i, 5:] - real[i, i, 4] for i in range(len(names))])[None], change.shape)
    predictions["pure_reset"] = np.array([[
        (np.interp(retained + 1, days, real[j, j]) - real[j, j, 0]) if a != b else predictions["pure_calendar"][i, j]
        for j, b in enumerate(names)] for i, a in enumerate(names)])
    predictions["persistence"] = np.zeros_like(change)
    scores = {}
    for name, pred in predictions.items():
        rand_regret = []
        mistakes = []
        for i in range(len(names)):
            minimum = np.isclose(pred[i, :, -1], np.min(pred[i, :, -1]), rtol=0, atol=1e-12)
            rand_regret.append(float(change[i, minimum, -1].mean() - change[i, :, -1].min()))
            mistakes.append(int(np.sum((np.sign(pred[i, :, -1] - pred[i, i, -1])
                                        != np.sign(change[i, :, -1] - change[i, i, -1])))))
        contrasts = pred - np.stack([pred[i, i] for i in range(len(names))])[:, None, :]
        real_contrasts = change - np.stack([change[i, i] for i in range(len(names))])[:, None, :]
        score = {"D28_regret": float(np.mean(rand_regret)), "mismatched_switch_signs": sum(mistakes),
                 "change": rmse(pred - change), "D21_to_D28": rmse(
                     (pred[:, :, -1] - pred[:, :, 1]) - (change[:, :, -1] - change[:, :, 1])),
                 "switch_vs_continue_D28": rmse((contrasts - real_contrasts)[~np.eye(len(names), dtype=bool), -1])}
        if name in open_abs:
            score["D28_open_absolute"] = rmse(open_abs[name][:, :, -1] - real[:, :, -1])
        scores[name] = score
    return scores, {"change": change, "real": real, **predictions}


def mcf7_sweep(root):
    values = loadmat(root / "original/matlab code/cellnum.mat", simplify_cells=True)
    days = np.array([0, 1, 3, 6, 7, 14, 21, 28], dtype=float)
    menus = []
    for title, a, b in (("3A", "E210nM_palbo250nM", "E2dep"),
                        ("3B", "E210nM_palbo500nM", "E210nM_ICI500nM")):
        menus.append((title, days, [values["Cellnum_" + k] for k in (a, b)],
                      values["Cellnum_Alter_" + a + "_" + b]))
    long = values["Cellnum_Long10week"]
    a, b = "E210nM_palbo750nM", "E210nM_ICI750nM"
    menus.append(("4A", long["time"], [long[k]["w0tow5"] for k in (a, b)], long["Alter_" + a + "_" + b]["w0tow5"]))
    scores = {}
    archives = {}
    for title, grid, arms, held in menus:
        curves = []
        for arm in arms:
            finite = np.isfinite(arm).all(axis=0)
            curves.append((grid[finite], np.log(np.mean(arm[:, finite], axis=0))))
        allowed = min(curve[0][-1] for curve in curves)
        rates = [pure_fit(*curve) for curve in curves]
        selected = (grid > 7) & (grid <= allowed) & np.isfinite(held).all(axis=0) & (grid % 7 == 0)
        times = grid[selected]
        assert len(times) > 0
        lookup = {int(t): k for k, t in enumerate(grid)}
        truth_end = np.log(held[:, selected].mean(axis=0))
        truth_last = truth_end - np.log(held[:, [lookup[int(t - 7)] for t in times]].mean(axis=0))
        scores[title] = {"days": times.tolist()}
        for name, model, reset in (("stationary", 0, False), ("phase_calendar", 1, False),
                                   ("phase_reset", 1, True), ("pure_calendar", None, False),
                                   ("pure_reset", None, True)):
            by_time = []
            for t in times:
                segments = int(t // 7)
                intervals = []
                for j in range(segments):
                    action = j % 2
                    age = 0 if reset else 7 * j
                    if model is None:
                        curve = curves[action]
                        gain = np.diff(np.interp([age, age + 7], *curve))[0]
                    else:
                        gain = expected(rates[action][model], age, 7.)
                    intervals.append(gain)
                by_time.append((sum(intervals), intervals[-1]))
            pred = np.array(by_time)
            scores[title][name] = {"open": rmse(pred[:, 0] - truth_end),
                                   "last_change": rmse(pred[:, 1] - truth_last)}
            archives[f"{title}_{name}"] = pred
        archives[f"{title}_target"] = np.column_stack([truth_end, truth_last])
    return scores, archives


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(exist_ok=False)
    os.chdir(source)
    a, raw = a204_sweep()
    m, measured = mcf7_sweep(source)
    np.savez_compressed(out / "a204.npz", **raw)
    np.savez_compressed(out / "mcf7.npz", **measured)
    (out / "scores.json").write_text(json.dumps({"A204": a, "MCF7": m}, indent=2) + "\n")


if __name__ == "__main__":
    main()
