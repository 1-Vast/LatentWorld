"""Fit the authors' OOD MLP and PCA-ridge with the same verified input coordinates."""
import argparse
import ast
import contextlib
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

from paper_panel import ARCHIVE, PaperPanel, fingerprint


def fit_authors(panel, columns, out, historical_source=None):
    source = historical_source or ARCHIVE / "official/baseMLP.py"
    expected = ("111d5ed16a818f114588a8553e9444f17c60e9c11e533abda213ec23927355cf" if historical_source
                else "34139f298d035d5ae30c064d42d19083838e4c2dbd817c64969f90ea01a58ee8")
    if fingerprint(source, "sha256") != expected:
        raise ValueError("unexpected author version")
    nodes = [n for n in ast.parse(source.read_text()).body if getattr(n, "name", None) in ("OneHiddenLayerMLP", "trainModel")]
    scope = globals().copy()
    exec(compile(ast.Module(body=nodes, type_ignores=[]),str(source),"exec"),scope)
    out = out.resolve()
    out.mkdir(exist_ok=True)
    os.chdir(out)
    pred_mlp, pred_reg = [], []
    for held, drug in panel.labels:
        history, endpoints = [], []
        comparison = (panel.action == drug) | (panel.action == "control")
        for line in dict.fromkeys(panel.cell[comparison]):
            if line == held:
                continue
            controls = np.flatnonzero((panel.cell == line) & (panel.action == "control"))
            treated = np.flatnonzero((panel.cell == line) & (panel.action == drug))
            n = min(len(controls),len(treated))
            inputs, outputs = (treated,controls) if historical_source else (controls,treated)
            history.append(panel.expression[inputs[:n]][:,columns])
            endpoints.append(panel.expression[outputs[:n]])
        x, y = np.concatenate(history), np.concatenate(endpoints)
        _, test_vehicles = panel.fold(held)
        query = panel.expression[test_vehicles][:, columns]
        pc = PCA(n_components=min(100,len(x),len(columns)),random_state=42)
        reg = Ridge(random_state=42).fit(pc.fit_transform(x),y)
        pred_reg.append(reg.predict(pc.transform(query)).mean(0,dtype=np.float64))
        np.random.seed(73)
        torch.manual_seed(73)
        key = f"{held}-{drug}"
        with open(key+".log","w") as file, contextlib.redirect_stdout(file):
            model = scope["trainModel"](x,y,key,batch_size=128)
        with torch.inference_mode():
            outputs = [model(torch.from_numpy(v.copy()).cuda()).cpu().numpy() for v in np.array_split(query,5)]
        pred_mlp.append(np.concatenate(outputs).mean(0,dtype=np.float64))
        print(held,drug,flush=True)
    for method, predictions in [("baseMLP",pred_mlp),("baseReg",pred_reg)]:
        np.savez_compressed(f"{method}.npz",labels=panel.labels,pred=np.stack(predictions),columns=columns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kaggle", type=Path)
    parser.add_argument("--verified", type=Path)
    parser.add_argument("--full-axis", action="store_true")
    parser.add_argument("--historical-source", type=Path, help="Fixed 2025 source for reproducing the archived reversed training direction")
    parser.add_argument("--out", type=Path, default=Path("author103"))
    args = parser.parse_args()
    if args.kaggle:
        from kaggle import KagglePanel
        schema = ARCHIVE.parent / "fusion/schema.npz"
        panel = KagglePanel(args.kaggle,schema,args.verified)
        cols, _ = panel.overlap(np.load(schema)["gene"])
    else:
        panel = PaperPanel()
        cols, _ = panel.overlap(panel.obs["feature"])
    if args.full_axis:
        cols = np.arange(panel.expression.shape[1])
    if args.historical_source and not args.full_axis:
        raise ValueError("the archival direction check uses the source's full 5000 input positions")
    fit_authors(panel,cols,args.out,args.historical_source)
