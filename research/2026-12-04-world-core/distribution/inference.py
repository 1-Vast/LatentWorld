"""Export a self-contained two-step checkpoint and forecast from normalized single cells."""
import argparse
import json
from pathlib import Path

import numpy as np

from population import PANELS, STUDIES, decode, distances, feature, kernel, load, repair, weights


def forecast(cells, ckpt):
    """Cells are nonnegative, natural-log normalized expression in ckpt["genes"] order."""
    expr = np.asarray(cells, dtype="f4")
    if expr.ndim != 2 or not len(expr) or expr.shape[1] != len(ckpt["genes"]) or not np.isfinite(expr).all():
        raise ValueError("A nonempty cells by checkpoint genes matrix with finite normalized values is required")
    z = ((expr - ckpt["mean"])/ckpt["scale"] - ckpt["pc_mean"]) @ ckpt["pc"].T
    labels = distances(z, ckpt["anchors"]).argmin(1)
    ref = ckpt["ref"]
    state = np.zeros((1,len(ref[0]),len(ckpt["genes"])+1))
    for k in range(len(ref[0])):
        block = expr[labels == k]
        p = len(block) / len(expr)
        state[0,k,0] = p
        state[0,k,1:] = block.sum(0, dtype="f8")/len(expr) - p*ref[0,k]
    states, expression = [state], [decode(state, ref[0])]
    for t in (0,1):
        pref = str(t)+"_"
        dx = state - ckpt[pref+"center_source"]
        prior = np.einsum("ij,nig->njg", ckpt[pref+"route"], dx)
        prior[...,1:] *= ckpt[pref+"retention"]
        features = [(v-ckpt[pref+f"f{j}_center"]) / ckpt[pref+f"f{j}_scale"]
                    for j,v in enumerate(feature(state,ref[t]))]
        gram = kernel(np.concatenate(features,1), ckpt[pref+"kernel_train"], str(ckpt["kernel"]))
        delta = (gram @ ckpt[pref+"kernel_coef"]).reshape(state.shape)
        state = repair(prior + ckpt[pref+"center_target"] + ckpt[pref+"kernel_center"] + delta, ref[t+1])
        states.append(state)
        expression.append(decode(state, ref[t+1]))
    return np.concatenate(states), np.concatenate(expression)


def export(root):
    report = {}
    for study in STUDIES:
        panel, cells = load(study)
        selected = json.loads((root/(study+".json")).read_text())["folds"]
        error, n = 0., 0
        paths = []
        for f in range(5):
            a = np.load(root/f"{study}-{f}.npz")
            ckpt = dict(np.load(root/f"coeff-{study}-{f}.npz"))
            ckpt.update({k:a[k] for k in ("mean","scale","pc","pc_mean","anchors","ref")})
            ckpt.update(genes=panel["genes"], hours=panel["hours"],
                        kernel=np.array(selected[f]["selected"]["composed"]["params"][-1]))
            ix = a["train"]
            w = weights(panel["culture"][ix])
            for t in (0,1):
                for j, v in enumerate(feature(a["state"][ix,t],a["ref"][t])):
                    center = w @ v
                    ckpt[f"{t}_f{j}_center"] = center
                    ckpt[f"{t}_f{j}_scale"] = np.sqrt(w @ ((v-center)**2).sum(1)) + 1e-5
            path = root/f"checkpoint-{study}-{f}.npz"
            np.savez_compressed(path, **ckpt)
            paths.append(path.name)
            with np.load(path) as checkpoint:
                loaded = dict(checkpoint)
            for i, row in enumerate(a["test"]):
                states, expr = forecast(cells[row][0], loaded)
                target = np.stack([a["state"][row,0],a["midpoint"][i],a["end_composed"][i]])
                error=max(error,float(np.max(np.abs(states-target))))
                error=max(error,float(np.max(np.abs(expr-decode(target,a["ref"])))))
                n += 1
        assert error < 1e-7
        report[study] = dict(checkpoints=paths,uncached_origins=n,maximum_difference=error)
    (root.parent/"inference.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_subparsers(dest="mode", required=True)
    build = modes.add_parser("export")
    build.add_argument("root", type=Path)
    infer = modes.add_parser("predict")
    infer.add_argument("checkpoint", type=Path)
    infer.add_argument("origin", type=Path, help="cells x genes natural-log normalized RNA .npy")
    infer.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "export":
        export(args.root)
    else:
        with np.load(args.checkpoint) as trained:
            state, rna = forecast(np.load(args.origin), dict(trained))
        np.savez_compressed(args.output, state=state, rna=rna)
