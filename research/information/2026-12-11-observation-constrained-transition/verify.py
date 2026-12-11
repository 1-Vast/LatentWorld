"""Recompute forecast errors, test the optimizer, and audit RNA model compatibility."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from allowed import Reader, compress, objective
from erk_probe import OUTCOME
from fish_probe import HELD, QREAD, READERS
from fish_joint import HISTORY, ACTION, read_cells
from fish_midpoint import UNITS
from kernel import histograms


def residual_floor(x, y):
    a = np.column_stack([np.vstack([x, -x]), -np.ones(2*len(x))])
    result = linprog(np.r_[np.zeros(x.shape[1]), 1], A_ub=a, b_ub=np.r_[y, -y],
                     bounds=[(0, 1)]*x.shape[1] + [(0, None)], method="highs")
    assert result.success
    return result.fun


def check_lp(assert_equal):
    p = np.array([.34, .33, .33])
    ids = np.array([0, 1])
    group = np.array([[.5, .5, 0], [0, .5, .5]])
    reader = Reader(3, group, np.array([.1, .55]), np.array([.35, .7]))
    queries = [[(1, reader)]]
    q, _ = compress(p, ids, np.empty((3, 0)), queries)
    # Separately enumerate intersections of six box planes and four culture planes.
    from itertools import combinations
    a = np.vstack([group, -group, np.eye(3), -np.eye(3)])
    b = np.r_[reader.upper, -reader.lower, np.ones(3), np.zeros(3)]
    points = []
    for which in combinations(range(len(a)), 3):
        h = a[list(which)]
        if np.linalg.matrix_rank(h) == 3:
            v = np.linalg.solve(h, b[list(which)])
            if np.all(a @ v <= b + 1e-10):
                points.append(v)
    vertices = np.stack(points)
    d = q-p
    assert_equal(objective(d, queries), np.max(np.abs(vertices @ d)))
    brute = np.linspace(0, 1, 10001)
    displacements = np.column_stack([brute, 1-brute, np.zeros_like(brute)])-p
    assert objective(d, queries) <= min(np.max(np.abs(displacements @ vertices.T), axis=1)) + 1e-7
    for trial in (np.array([-.4, .1, .3]), np.array([.3, -.2, -.1])):
        assert_equal(objective(trial, [[(1, Reader(3))]]), .5 * np.abs(trial).sum())


def main(root, workbook):
    checks = []

    def equal(x, y):
        diff = float(np.max(np.abs(x-y)))
        assert diff < 2e-8, diff
        checks.append(diff)

    check_lp(equal)
    panels, _, _ = read_cells(workbook)
    floors = []
    attribution = []
    with (root / "fish/FISH_RESULTS.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            culture, fold, budget, name = (row[k] for k in ("culture", "fold", "budget", "model"))
            with np.load(root / f"fish/fish_{culture}_{fold}_K{budget}.npz") as a:
                pred = a[name]
                labels = a["actual"]
                delta = (pred[2] - pred[0]) - (labels[2] - labels[0])
                equal(pred.sum(1), 1)
                equal((delta @ QREAD)**2, float(row["action_difference_mse"]))
                equal((delta @ HELD)**2, float(row["joint_external_mse"]))
                if name + "_cut" in a:
                    cut = a[name + "_cut"]
                    equal(cut.sum(1), 1)
                    assert np.all(cut >= 0)
                    if name != "dense":
                        assert max(np.count_nonzero(cut, axis=1)) <= int(budget)
                    equal(np.stack([cut[h] @ a["kernels"][s] for h,s in zip(HISTORY,ACTION)]), pred)
                if name == "observed":
                    read_branch = lambda v: (v[2] - v[0]) @ QREAD
                    error = read_branch(a["dense"]) - read_branch(labels)
                    old = read_branch(a["mean"]) - read_branch(a["dense"])
                    new = read_branch(pred) - read_branch(a["dense"])
                    drift = new**2 - old**2
                    cancellation = 2 * error * (new - old)
                    equal(drift + cancellation, (error+new)**2 - (error+old)**2)
                    attribution.append(dict(culture=culture, fold=fold, budget=budget,
                                            squared_drift=drift, cross_term=cancellation,
                                            total=drift+cancellation))
                if (fold, budget, name) == ("known", "3", "dense"):
                    i = list(UNITS).index(int(culture))
                    h = histograms(panels["all"], a["gates"])
                    x = np.delete(h, i, axis=0)
                    v, d = x[:,0], x[:,1]
                    for label, design, targets in (
                            ("D_to_V", d, x[:,2]),
                            ("D_to_T", d, x[:,4]),
                            ("V_and_D_to_T", np.vstack([v,d]), np.vstack([x[:,3],x[:,4]]))):
                        for j, y in enumerate((targets @ READERS).T):
                            floors.append(dict(culture=culture, model=label, query=j,
                                               rank=np.linalg.matrix_rank(design),
                                               min_radius=residual_floor(design,y)))
    with (root / "erk/ERK_RESULTS.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            day,dose,mode,budget,name = (row[k] for k in ("day","dose","mode","budget","model"))
            with np.load(root / f"erk/erk_{day}_{dose}_{mode}_K{budget}.npz") as a:
                pred = a[name + "_prediction"]
                truth = a["actual"]
                delta = ((pred[1] - pred[0]) - (truth[1] - truth[0])) @ OUTCOME
                equal(pred.sum(-1), 1)
                equal(np.mean(delta[:2]**2), float(row["seen_mse"]))
                equal(np.mean(delta[2:]**2), float(row["new_horizon_mse"]))
                equal(((pred[1,-1]-pred[0,-1]) @ a["fra1_readout"]-a["fra1_label"])**2,
                      float(row["fra1_mse"]))
                if name + "_cut" in a:
                    cut = a[name + "_cut"]
                    equal(cut.sum(), 1)
                    if name != "dense":
                        assert np.count_nonzero(cut) <= int(budget)
                    new = np.empty_like(pred)
                    for action, kernel in enumerate(a["kernels"]):
                        v = cut.copy()
                        for step in range(4):
                            v = v @ kernel
                            new[action,step] = v
                    equal(new, pred)
    with (root / "FISH_COMPATIBILITY.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(floors[0]))
        writer.writeheader()
        writer.writerows(floors)
    with (root / "FISH_ATTRIBUTION.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(attribution[0]))
        writer.writeheader()
        writer.writerows(attribution)
    print(json.dumps(dict(numerical_checks=len(checks), max_abs_error=max(checks))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("workbook", type=Path)
    a = parser.parse_args()
    main(a.runs, a.workbook)
