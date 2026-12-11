"""Real-stage, cross-plate population-change forecasts on the frozen Cuomo folds."""

import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn


PENALTIES = [0.25, 1, 4, 16, 64]
AMPLITUDES = [0, 0.25, 0.5, 0.75, 1]
SEEDS = [13, 23, 37, 47, 59]


def collect(panel, rowmask, raw, stage):
    rows = np.flatnonzero(rowmask & panel["eligible"][:, stage])
    plates = panel["plate_ids"][rows, stage:stage + 2].astype(str)
    indices = np.argsort(plates, axis=2)
    values = np.take_along_axis(raw[rows, stage:stage + 2], indices[..., None], axis=2)
    layout = np.take_along_axis(plates, indices, axis=2).reshape(len(rows), 4)
    x, middle = values[:, 0], values[:, 1]
    target = middle.mean(axis=1, keepdims=True) - x[:, ::-1]
    return dict(x=x, target=target, middle=middle, layout=layout, groups=panel["unit"][rows],
                donors=panel["donor"][rows], ids=panel["ids"][rows])


def sample_weight(groups):
    _, inv, n = np.unique(groups, return_inverse=True, return_counts=True)
    return np.repeat(1.0 / (len(n) * n[inv] * 2), 2)


def macro_mse(actual, predicted):
    return float(np.mean((actual - predicted) ** 2))


def train_mlp(x, residual, weights, seed, at):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Linear(x.shape[-1], 12), nn.Tanh(), nn.Linear(12, x.shape[-1]))
    xx, yy, ww, xt = [torch.tensor(a, dtype=torch.float32) for a in (x, residual, weights, at)]
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=0.001)
    for _ in range(160):
        opt.zero_grad()
        loss = (((net(xx) - yy) ** 2).mean(dim=1) * ww).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        return net(xt).numpy().astype(float)


def run_stage(train, dev, test):
    x0, y0 = train["x"].reshape(-1, 64), train["target"].reshape(-1, 64)
    w = sample_weight(train["groups"])
    xref, drift = w @ x0, w @ y0
    x, y = x0 - xref, y0 - drift
    gram = (x.T * w) @ x
    cross = (x.T * w) @ y
    regs = [np.linalg.solve(gram + np.eye(64) * p * np.trace(gram) / 64, cross) for p in PENALTIES]
    xd = dev["x"] - xref
    rd = [macro_mse(dev["target"], drift + xd @ a) for a in regs] if len(xd) else []
    ridge_pick = int(np.argmin(rd)) if rd else PENALTIES.index(4)
    strong = regs[PENALTIES.index(4)]
    dx = np.concatenate((dev["x"], test["x"])) - xref
    side = np.stack([train_mlp(x, y - x @ strong, w, s, dx.reshape(-1, 64))
                     .reshape(dx.shape) for s in SEEDS])
    base = drift + dx @ strong
    dev_end = len(xd)
    md = [macro_mse(dev["target"], base[:dev_end] + a * side[:, :dev_end].mean(axis=0))
          for a in AMPLITUDES] if dev_end else []
    gain = AMPLITUDES[int(np.argmin(md))] if md else 0.5
    mlp_each = base[None, dev_end:] + gain * side[:, dev_end:]
    scores = dict(development_ridge_mse=rd, development_mlp_mse=md,
                  ridge_penalty=PENALTIES[ridge_pick], nonlinear_amplitude=gain)
    outputs = dict(reference=np.broadcast_to(drift, test["target"].shape),
                   ridge=drift + (test["x"] - xref) @ regs[ridge_pick],
                   mlp=mlp_each.mean(axis=0))
    outputs.update({f"mlp_seed_{s}": a for s, a in zip(SEEDS, mlp_each)})
    return scores, outputs


def step():
    p = argparse.ArgumentParser()
    for k in ("previous", "panel", "features", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.previous))
    from experiment import load_panel, split, features
    from score_known import report

    torch.set_num_threads(1)
    panel = load_panel(args.panel, True)
    raw = features(panel, np.ones(len(panel["ids"]), bool), args.features)[1]
    ledger, arrays = [], {}
    for group, tr, dv, te in split(panel):
        for stage in range(2):
            train, dev, test = (collect(panel, role, raw, stage) for role in (tr, dv, te))
            if not len(test["ids"]):
                continue
            stats, predictions = run_stage(train, dev, test)
            key = f"{group}_{stage}"
            for name, a in dict(**test, **predictions).items():
                arrays[key + "__" + name] = a
            ledger.append(dict(key=key, test=group, start_h=stage*24, **stats,
                               training_ids=train["ids"].tolist(), development_ids=dev["ids"].tolist(),
                               ndonors=len(test["donors"])))
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out/"predictions.npz", **arrays)
    meta = dict(seed_list=SEEDS, folds=ledger, ridge_penalties=PENALTIES, mlp_amplitudes=AMPLITUDES,
                python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                protocol_hash=hashlib.sha256((Path(__file__).parent/"PROTOCOL.md").read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(args.panel.read_bytes()).hexdigest(),
                features_sha256=hashlib.sha256(args.features.read_bytes()).hexdigest())
    (args.out/"development.json").write_text(json.dumps(meta,indent=2)+"\n",encoding="utf-8")
    report(args.out)


if __name__ == "__main__":
    step()
