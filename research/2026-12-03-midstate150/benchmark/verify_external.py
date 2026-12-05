"""Independently rescore held PBMC measurements and replay folds with outcomes inaccessible."""
import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.stats import pearsonr

from kaggle import KagglePanel, read_col
from paper_panel import ARCHIVE


def observed(root):
    with h5py.File(root/"KaggleCrossCell.h5ad", "r") as f:
        cells = read_col(f["obs/condition1"])
        actions = read_col(f["obs/condition2"])
        keys = sorted(set(zip(cells, actions)))
        totals = {key: np.zeros(f["X"].shape[1], dtype=np.float64) for key in keys}
        counts = {key: 0 for key in keys}
        for start in range(0, len(cells), 256):
            block = f["X"][start:start+256].astype(np.float64)
            indices = np.arange(start, start+len(block))
            for key in set(zip(cells[indices], actions[indices])):
                take = (cells[indices] == key[0]) & (actions[indices] == key[1])
                totals[key] += block[take].sum(0)
                counts[key] += int(take.sum())
    return {key: totals[key]/counts[key] for key in keys}, counts


def scores(root, pred_dir, panel):
    truth, counts = observed(root)
    packet = json.loads((pred_dir/"scores.json").read_text())
    comparisons = {}
    for name in packet["scores"]["5000"]:
        if name.startswith("authors-kaggle"):
            prefix, model = name.rsplit("-", 1)
            p = np.load(root/prefix/(model+".npz"))
        elif name == "direct_origin_drug":
            p = np.load(root/"kaggle-direct.npz")
        elif name == "vehicle":
            p = {"labels": panel.labels, "pred": np.stack([truth[(c,"control")] for c,_ in panel.labels])}
        else:
            p = np.load(pred_dir/(name+".npz"))
        np.testing.assert_array_equal(p["labels"], panel.labels)
        for label, cols in (("5000", np.arange(5000)), ("verified", panel.validated)):
            per_cell = {}
            for (cell, action), guess in zip(p["labels"], p["pred"]):
                x = truth[cell, "control"][cols]
                y = truth[cell, action][cols]
                est = guess[cols].astype(np.float64)
                delta = est-x
                corr = None if not np.ptp(delta) else float(pearsonr(delta, y-x)[0])
                per_cell.setdefault(cell, []).append((np.linalg.norm(est-y)**2/len(y), corr))
            max_mse, max_corr = 0., 0.
            for cell, values in per_cell.items():
                previous = packet["scores"][label][name]["by_line"][cell]
                max_mse = max(max_mse, abs(np.mean([x[0] for x in values])-previous["mse"]))
                finite = [x[1] for x in values if x[1] is not None]
                assert len(finite) == previous["pcc_count"]
                if finite:
                    max_corr = max(max_corr, abs(np.mean(finite)-previous["pcc_delta"]))
            if max_mse > 2e-7 or max_corr > 2e-6:
                raise ValueError((name, label, max_mse, max_corr))
            comparisons[name+"/"+label] = {"MSE_max_abs": max_mse, "PCC_max_abs": max_corr}
    return dict(cells=sum(counts.values()), measured_queries=len(panel.labels),
                methods=len(packet["scores"]["5000"]), rescored=comparisons)


def guarded(root, pred_dir, weights, native, panel):
    sys.path.insert(0, str(native.resolve()))
    from drug import fit
    torch.set_num_threads(1)
    archived = np.load(pred_dir/"paired-natural.npz")
    expression = panel.expression
    replay_dir = pred_dir/"guarded-replay"
    replay_dir.mkdir(exist_ok=True)
    result = {}
    for held in panel.lines:
        forbidden = (panel.cell == held) & (panel.action != "control")

        class CheckedExpression:
            reads = 0

            def __getitem__(self, rows):
                if forbidden[rows].any():
                    raise RuntimeError(f"fold {held} read a withheld treatment")
                self.reads += len(rows)
                return expression[rows]

        panel.expression = CheckedExpression()
        guess, _, _ = fit(panel, held, weights/"paired-natural.pt", "paired-natural", replay_dir, 140)
        take = panel.labels[:,0] == held
        ids = [panel.drugs.index(a) for a in panel.labels[take,1]]
        err = np.abs(archived["pred"][take]-guess[ids]).max()
        if err > 5e-5:
            raise ValueError(f"guarded prediction mismatch for {held}: {err}")
        result[held] = dict(masked_treated=int(forbidden.sum()),
                            successful_row_reads=int(panel.expression.reads), max_prediction_diff=float(err))
    panel.expression = expression
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--native", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    args = ap.parse_args()
    panel = KagglePanel(args.root, ARCHIVE.parent/"fusion/schema.npz", args.root/"verified-symbols.npz")
    audit = scores(args.root, args.out, panel)
    audit["guarded_replay"] = guarded(args.root, args.out, args.weights, args.native, panel)
    (args.out/"verification.json").write_text(json.dumps(audit, indent=2))
