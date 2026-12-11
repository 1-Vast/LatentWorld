"""Explicit pulse expansion and independent score checks on frozen schedules."""

import json
from pathlib import Path
import sys

import numpy as np


def explicit(light, model, K, recursive, erase=None, full=False):
    A, b, C, D, Q = [model[k] for k in ("A", "b", "C", "D", "Q")]
    if full:
        Q = np.eye(len(A))
    times = np.flatnonzero(light)
    power = np.empty((len(light), len(b), len(b)))
    power[0] = np.eye(len(b))
    for t in range(1, len(power)):
        power[t] = power[t-1] @ A
    impulses = np.zeros((len(times), len(b)))
    for j, t in enumerate(times):
        previous = impulses[:j] if recursive else np.broadcast_to(b, (j, len(b)))
        total = np.einsum("nij,nj->i", power[t-times[:j]-1], previous)
        impulses[j] = b if t == erase else b + K @ Q @ total
    y = D * light.astype(float)
    response = C @ power
    for t, v in zip(times, impulses):
        y[t+1:] += response[:len(y)-t-1] @ v
    return y


def verify(folder):
    result = json.loads((folder / "scores.json").read_text(encoding="utf-8"))
    worst = 0.0
    checks = {}

    def check(y, old):
        nonlocal worst
        difference = float(np.max(np.abs(y - old), initial=0))
        worst = max(worst, difference)
        assert difference < 1e-10, difference

    paths = sorted(folder.glob("irregular_*.npz"))
    for file, (day, s) in zip(paths, sorted(result["irregular"]["days"].items())):
        with np.load(file, allow_pickle=False) as f:
            count = 0
            for suffix, mat in (("same_K", "K"), ("refit_K", "feedback")):
                signals = {}
                for name, future in (("pairs_", False), ("recursion_", True)):
                    output = explicit(f["light"], f, f[mat], future)
                    check(output, f["path_" + name + suffix])
                    signals[name + suffix] = output
                count += 2
                for key in sorted(k for k in f.files if k.endswith("_actual")):
                    root = key.removesuffix("actual")
                    score, base = f[root+"score"], f[root+"base"]
                    for name, y in signals.items():
                        response = y[score] - y[base, None]
                        check(response[0] - response[1], f[root + name])
                        count += 1
            for mode in ("quadratic", "recursive"):
                for impact, rec in (("pairs", False), ("recursion", True)):
                    name = f"contractive_{impact}_{mode}"
                    y = explicit(f["light"], f, f["contractive_" + mode], rec, full=True)
                    check(y, f["path_" + name])
                    count += 1
                    for key in sorted(k for k in f.files if k.endswith("_actual")):
                        root = key.removesuffix("actual")
                        response = y[f[root+"score"]] - y[f[root+"base"], None]
                        check(response[0] - response[1], f[root + name])
                        count += 1
            checks[day] = count
            for name in s["mse"]:
                values = {}
                for key in sorted(k for k in f.files if k.endswith("_actual")):
                    root = key.removesuffix("actual")
                    pair = f[root+"events"]
                    values.setdefault(tuple(np.diff(pair[0])), []).append(np.mean((f[root+name]-f[key])**2))
                check(np.mean([np.mean(v) for v in values.values()]), s["mse"][name])
    with np.load(folder / "pooled_model.npz", allow_pickle=False) as m:
        for file in sorted(folder.glob("*_ordered.npz")):
            with np.load(file, allow_pickle=False) as f:
                check(f["view0_cache"], f["view1_cache"])
                output = []
                for i in (0, 1):
                    y = explicit(f[f"view{i}_light"], m, m["feedback"], True)
                    t = int(f[f"view{i}_probe"])
                    output.append(y[t+1:t+1+len(f["actual"])] - y[t-1])
                check(output[0]-output[1], f["recursion_refit_K"])
                output = []
                for i in (0, 1):
                    y = explicit(f[f"view{i}_light"], m, m["contractive_recursive"], True, full=True)
                    t = int(f[f"view{i}_probe"])
                    output.append(y[t+1:t+1+len(f["actual"])] - y[t-1])
                check(output[0]-output[1], f["contractive_recursion_recursive"])
            checks[file.stem] = 3
        for file in sorted(folder.glob("external_*_v*.npz")):
            with np.load(file, allow_pickle=False) as f:
                y = explicit(f["light"], m, m["feedback"], True)
                i, b = f["order_index"], f["factual_index"]
                contrast = y[i[:, 1:]] - y[i[:, :1]]
                check(contrast[0]-contrast[1], f["order_recursion_refit_K"])
                check(y[b[:, 1:]]-y[b[:, :1]], f["factual_recursion_refit_K"])
                y = explicit(f["light"], m, m["contractive_recursive"], True, full=True)
                contrast = y[i[:, 1:]] - y[i[:, :1]]
                check(contrast[0]-contrast[1], f["order_contractive_recursion_recursive"])
                check(y[b[:, 1:]]-y[b[:, :1]], f["factual_contractive_recursion_recursive"])
            checks[file.stem] = 4
    return dict(checks=checks, total=sum(checks.values()), max_discrepancy=worst)


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
