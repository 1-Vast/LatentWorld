"""Single-step, known compounds on jointly held-out backgrounds using native step."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from slice import PARENT

sys.path.insert(0, str(PARENT))
from drug import fit


class Panel:
    def __init__(self):
        meta = json.loads(Path("panel-meta.json").read_text())
        d = np.load("expression.npz")
        self.expression = d["x"]
        self.cell = d["cell"]
        self.action = d["action"]
        self.genes = d["genes"]
        self.obs = pd.DataFrame({"replicate": np.zeros(len(self.cell), int)})
        self.drugs = meta["actions"]
        self.train_lines = meta["train_lines"]
        self.test_lines = meta["test_lines"]

    def fold(self, test):
        return np.flatnonzero(np.isin(self.cell, self.train_lines)), np.flatnonzero(
            (self.cell == test) & (self.action == "control")
        )

    def overlap(self, genes):
        dest = {x: i for i, x in enumerate(genes)}
        return np.arange(len(self.genes)), np.array([dest[x] for x in self.genes], int)

    def aggregated(self, line):
        return np.stack(
            [
                self.expression[(self.cell == line) & (self.action == a)].mean(
                    0, dtype=np.float64
                )
                for a in ["control"] + self.drugs
            ]
        )


def kernel(train_x, train_y, x, penalty):
    mu = train_x.mean(0)
    x1 = train_x - mu
    x2 = x - mu
    norms = (x1 * x1).sum(1)
    dn = float(norms.mean()) or 1.0
    return (x2 @ x1.T / dn) @ np.linalg.solve(
        x1 @ x1.T / dn + penalty * np.eye(len(x1)), train_y.reshape(len(x1), -1)
    ).reshape(len(x1), -1)


def predict_direct(x, y, xt, p):
    avg = y.mean(0)
    out = kernel(x, y - avg, xt, p)
    return avg + out.reshape(len(xt), *y.shape[1:])


def main(args):
    panel = Panel()
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    train = np.array([panel.aggregated(l) for l in panel.train_lines])
    test = np.array([panel.aggregated(l) for l in panel.test_lines])
    x, y = train[:, 0], train[:, 1:] - train[:, :1]
    xt = test[:, 0]
    choices = []
    for pen in [0.03, 0.3, 3.0, 30.0, 1e6]:
        vals = []
        for i in range(len(x)):
            tr = np.arange(len(x)) != i
            vals.append(
                np.mean(
                    (predict_direct(x[tr], y[tr], x[i : i + 1], pen)[0] - y[i]) ** 2
                )
            )
        choices.append((np.mean(vals), pen))
    penalty = float(min(choices)[1])
    common = xt[:, None] + y.mean(0)
    base = {
        "common": common,
        "direct": xt[:, None] + predict_direct(x, y, xt, penalty),
        "absolute_training_drug_mean": np.broadcast_to(
            train[:, 1:].mean(0), common.shape
        ),
        "control_only": np.repeat(xt[:, None], len(panel.drugs), axis=1),
    }
    truth = test[:, 1:]
    np.savez_compressed(out / "base.npz", truth=truth, source=xt, **base)
    (out / "base.json").write_text(
        json.dumps(
            dict(
                penalty=penalty,
                loo_train_choices=choices,
                regression="linear kernel of full matched RNA vector, drug-specific residual over mean response",
            ),
            indent=2,
        )
    )
    for arm in args.arms:
        predictions = []
        receipts = []
        ck = PARENT / args.weights / (arm + ".pt")
        for i, held in enumerate(panel.test_lines):
            v, c, info = fit(panel, held, ck, arm, out, args.steps)
            np.testing.assert_allclose(c, common[i], atol=1e-12)
            predictions.append(v)
            receipts.append(info)
        np.savez_compressed(out / (arm + ".npz"), prediction=np.stack(predictions))
        (out / (arm + ".json")).write_text(json.dumps(receipts, indent=2))
        print(arm, "completed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=140)
    parser.add_argument(
        "--arms",
        nargs="+",
        default=["paired-natural", "rna-natural", "initial-natural"],
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    main(args)
