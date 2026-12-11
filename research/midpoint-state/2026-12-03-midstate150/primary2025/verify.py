"""Recompute the observed endpoints and module predictions from remote artifacts."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

from fit_panel import Panel, PARENT
from drug import build_fold
from native import restore


def pearson(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    norm = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    out = np.full(norm.shape, np.nan)
    np.divide((a * b).sum(-1), norm, out=out, where=norm > 1e-12)
    return out


def score(pred, end, ctrl):
    rmse = np.sqrt(np.mean((pred - end) ** 2, axis=(1, 2)))
    rho = pearson(pred - ctrl[:, None], end - ctrl[:, None])
    by = [float(np.nanmean(row)) if np.isfinite(row).any() else None for row in rho]
    return dict(
        mean_line_rmse=float(rmse.mean()),
        rmse_by_test_line=rmse.tolist(),
        mean_delta_pearson=float(np.nanmean(rho)) if np.isfinite(rho).any() else None,
        pearson_by_test_line=by,
    )


def replay(panel, weight, held, saved):
    model, _, ck = restore(weight)
    fit = torch.load(saved, map_location="cpu", weights_only=True)
    model.transition.load_state_dict(fit["transition"])
    model.eval()
    groups, mask, gi, ai, mu, origin, basis, scale, _, _ = build_fold(panel, held, ck)
    use = torch.as_tensor(mask, device="cuda")[None, None]
    r = groups[-1][1]
    x = torch.as_tensor(r, device="cuda")[None]
    d = len(panel.drugs)
    with torch.inference_mode():
        z = model.normalize(model.encoder(x, use.expand_as(x))[0]).expand(d, -1, -1)
        s = dict(
            z=z,
            valid=torch.ones(z.shape[:2], dtype=torch.bool, device=z.device),
            context=z.new_zeros(d, model.config.width),
        )
        do = torch.nn.functional.one_hot(
            torch.arange(d, device=z.device), model.config.action_dim
        ).float()[:, None]
        zero = torch.zeros_like(do)
        kw = dict(
            elapsed_hours=z.new_full((d,), 24.0),
            event=torch.ones(d, dtype=torch.long, device=z.device),
            source_kind="contemporaneous_control",
        )
        action = model.state_mean(model.step(s, do, zero, **kw)) - model.state_mean(
            model.step(s, zero, zero, **kw)
        )
        y = (action @ fit["read"]["weight"].to(z.device).T).cpu().numpy() - fit[
            "center"
        ].numpy()
    return origin + mu + (y * scale) @ basis


def main(out, weights):
    out = Path(out)
    panel = Panel()
    meta = json.loads(Path("panel-meta.json").read_text())
    store = np.load(out / "base.npz")
    d = np.load("expression.npz")
    assert len(set(d["barcode"])) == len(d["barcode"])
    truth = []
    control = []
    for line in panel.test_lines:
        xx = d["x"][d["cell"] == line]
        aa = d["action"][d["cell"] == line]
        control.append(np.average(xx[aa == "control"].astype("float64"), axis=0))
        truth.append(
            [np.average(xx[aa == a].astype("float64"), axis=0) for a in panel.drugs]
        )
    end = np.asarray(truth)
    ctrl = np.asarray(control)
    assert np.array_equal(end, store["truth"]) and np.array_equal(ctrl, store["source"])
    scores = {
        k: score(store[k], end, ctrl)
        for k in store.files
        if k not in ("truth", "source")
    }
    errs = {}
    hashes = {}
    for file in sorted(out.glob("*-natural.npz")):
        arm = file.stem
        a = np.load(file)["prediction"]
        scores[arm] = score(a, end, ctrl)
        checkpoint = PARENT / weights / (arm + ".pt")
        hashes[arm] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        err = []
        for i, held in enumerate(panel.test_lines):
            reproduced = replay(panel, checkpoint, held, out / f"{arm}-{held}.pt")
            err.append(float(np.max(np.abs(reproduced - a[i]))))
        errs[arm] = err
        assert max(err) < 2e-5
    report = dict(
        source=weights,
        test_lines=panel.test_lines,
        train_lines=panel.train_lines,
        actions=panel.drugs,
        retained_cells=len(d["x"]),
        scanned_unique_cells=meta["n_read"],
        endpoint_genes=len(d["genes"]),
        metrics=scores,
        replay_max_abs=errs,
        source_weights_sha256=hashes,
    )
    (out / "verified.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print([(k, round(v["mean_line_rmse"], 5)) for k, v in scores.items()], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    main(*sys.argv[1:])
