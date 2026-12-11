"""Train the ten frozen Stage 1A arms and record RNA-only evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from torch import nn
from torch.nn.functional import normalize

from acquire import ROOT, digest
from prepare import EXTERNAL


SEEDS = (7, 29, 97)
RANK = 24
ARMS = (
    ("P01", 0.0, "none"), ("P02", .30, "none"), ("P03", .50, "none"),
    ("P04", .30, "independent"), ("P05", .30, "means"), ("P06", .30, "variance"),
    ("P07", .30, "anchors"), ("P08", .30, "shuffled"), ("P09", .30, "all"),
    ("P10", .30, "both"),
)


class AE(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(dim, 64), nn.GELU(), nn.Linear(64, RANK))
        self.decoder = nn.Sequential(nn.Linear(RANK, 64), nn.GELU(), nn.Linear(64, dim))

    def encode(self, x):
        with torch.no_grad():
            return self.encoder(torch.as_tensor(x, dtype=torch.float32)).numpy()

    def decode(self, z):
        with torch.no_grad():
            return self.decoder(torch.as_tensor(z, dtype=torch.float32)).numpy()


def masked_loss(net, values, rate, rng):
    if rate == 0:
        return ((net.decoder(net.encoder(values)) - values)**2).mean()
    mask = torch.rand(values.shape, generator=rng) < rate
    guess = net.decoder(net.encoder(values.masked_fill(mask, 0)))
    return ((guess - values)**2 * mask).sum()/mask.sum().clamp(min=1)


def anchor_pool(groups):
    rng = np.random.default_rng(370)
    all_rows, wrong_rows = [], []
    for label in sorted(set(groups)):
        eligible = np.flatnonzero(groups == label)
        selected = rng.choice(eligible, min(len(eligible), max(2, round(len(eligible)/10))), replace=False)
        all_rows.extend(selected)
        wrong_rows.extend(np.roll(selected, 1))
    return np.asarray(all_rows), np.asarray(wrong_rows)


def fit(x, a, groups, config, seed, epochs):
    _, rate, mode = config
    torch.manual_seed(seed)
    model = AE(x.shape[1])
    aux = AE(a.shape[1]) if mode != "none" else None
    optimizer = torch.optim.AdamW(list(model.parameters()) + (list(aux.parameters()) if aux else []),
                                  lr=.002, weight_decay=.001)
    tx, ta = torch.from_numpy(x), torch.from_numpy(a)
    rng_x = np.random.default_rng(seed + 1000)
    rng_a = np.random.default_rng(seed + 2000)
    rng_align = np.random.default_rng(seed + 3000)
    mask_x = torch.Generator().manual_seed(seed + 4000)
    mask_a = torch.Generator().manual_seed(seed + 5000)
    group_rows = [np.flatnonzero(groups == label) for label in sorted(set(groups))]
    anchors, wrong = anchor_pool(groups)
    for _ in range(epochs):
        rna_rows = rng_x.permutation(len(x))
        aux_rows = rng_a.permutation(len(a))
        for start in range(0, len(x), 128):
            ids = slice(start, start + 128)
            optimizer.zero_grad(set_to_none=True)
            loss = masked_loss(model, tx[rna_rows[ids]], rate, mask_x)
            if aux:
                loss = loss + masked_loss(aux, ta[aux_rows[ids]], .30, mask_a)
            if mode in {"means", "variance", "both"}:
                rows = group_rows[rng_align.integers(len(group_rows))]
                xr = rng_align.choice(rows, 128, replace=True)
                ar = rng_align.choice(rows, 128, replace=True)
                zr, za = model.encoder(tx[xr]), aux.encoder(ta[ar])
                align = (zr.mean(0) - za.mean(0)).square().mean()
                if mode == "variance":
                    align = align + (zr.std(0, unbiased=False) - za.std(0, unbiased=False)).square().mean()
                loss = loss + .5 * align
            if mode in {"anchors", "shuffled", "all", "both"}:
                lookup = np.arange(len(x)) if mode == "all" else anchors
                pairs = rng_align.choice(len(lookup), 128, replace=True)
                xr = lookup[pairs]
                ar = wrong[pairs] if mode == "shuffled" else xr
                zr = normalize(model.encoder(tx[xr]), dim=1)
                za = normalize(aux.encoder(ta[ar]), dim=1)
                loss = loss + .5 * (zr - za).square().sum(1).mean()
            loss.backward()
            optimizer.step()
    for net in (model, aux):
        if net:
            net.eval().requires_grad_(False)
    return model, aux


def standardize(x, train, floor=.10):
    center = x[train].mean(0)
    scale = np.maximum(x[train].std(0), floor)
    return (x - center)/scale, center, scale


def ridge(x, y, alpha):
    return Ridge(alpha=alpha, solver="cholesky").fit(x, y)


def rmse(guess, target):
    return float(np.sqrt(np.mean(np.square(guess - target), dtype=np.float64)))


def compact_scores(guess, target, groups):
    return {str(g): rmse(guess[np.asarray(groups) == g], target[np.asarray(groups) == g])
            for g in sorted(set(groups))}


def state_fingerprint(model):
    sha = hashlib.sha256()
    for value in model.state_dict().values():
        sha.update(value.numpy().tobytes())
    return sha.hexdigest()


def source_forecast(x, original, group, center, scale, transform, inverse):
    by_sample = {key: transform(x[group == key]).mean(0) for key in ("2-1", "2-2", "4-1")}
    delta = by_sample["4-1"] - (by_sample["2-1"] + by_sample["2-2"]) / 2
    initial = x[group == "4-2"]
    z0 = transform(initial)
    target = np.stack([original[group == key].mean(0) for key in ("6-1", "6-2")])
    x4 = original[group == "4-2"].mean(0)
    pred = x4 + (inverse(z0 + delta) - inverse(z0)).mean(0)*scale
    return pred, target


def direct_full(x, original, group, center, scale):
    ident = lambda u: u
    return source_forecast(x, original, group, center, scale, ident, ident)


def record_sctie(name, pred, target, scores, arrays):
    scores[name] = {g: rmse(pred, target[i]) for i, g in enumerate(("6-1", "6-2"))}
    arrays[name] = pred
    arrays["measured"] = target


def mask_error(net, z, mask):
    obs = np.where(mask, 0, z)
    guess = net.decode(net.encode(obs))
    return np.square(guess-z)[mask]


def ridge_baselines(x, a, train, dev, test, groups):
    ans, errors = {}, {}
    train_local = np.flatnonzero(train)
    anchors, wrong = anchor_pool(groups[train])
    for key, xr, ar in [("ridge10", anchors, anchors), ("ridge10shuffle", anchors, wrong),
                        ("ridge100", np.arange(train.sum()), np.arange(train.sum()))]:
        sx, sa = x[train_local[xr]], a[train_local[ar]]
        models = {c: ridge(sx, sa, c) for c in (1, 10, 100, 1000)}
        best = min(models, key=lambda c: rmse(models[c].predict(x[dev]), a[dev]))
        guess = models[best].predict(x[test])
        ans[key] = {"alpha": best, "dev": rmse(models[best].predict(x[dev]), a[dev]),
                    "test": compact_scores(guess, a[test], groups[test])}
        errors[key] = np.square(guess-a[test]).mean(1)
    ans["aux_train_mean"] = {"dev": rmse(np.zeros_like(a[dev]), a[dev]),
                             "test": compact_scores(np.zeros_like(a[test]), a[test], groups[test])}
    errors["aux_train_mean"] = np.square(a[test]).mean(1)
    return ans, errors


def selection(train, groups):
    unique = sorted(set(groups[train]))
    ranked = sorted(unique, key=lambda g: hashlib.sha256(g.encode()).digest())
    return train & np.isin(groups, ranked[:max(1, len(ranked)//4)])


def target_panel(path, genes, name):
    with np.load(path, allow_pickle=False) as panel:
        y = panel["mean"][:, :, [list(panel["gene"]).index(g) for g in genes]]
        if name == "cuomo":
            valid = (panel["cells"].min(1) >= 10) & np.isfinite(y).all((1, 2))
            group = panel["experiment"]
            train = (panel["split"] == "train") & valid
            test = (panel["split"] == "test") & valid
        else:
            valid = (panel["counts"].min(1) >= 10) & np.isfinite(y).all((1, 2))
            group = panel["donor"]
            component = panel["unit"]
            test = (component == "pool1") & valid
            train = (component == "pool10") & valid & ~np.isin(group, group[test])
    assert train.sum() and test.sum() and not (set(group[train]) & set(group[test]))
    return y.astype(np.float32), train, test, group


def external_forecast(raw, fit_rows, eval_rows, transform_factory, alpha, shared_shift=False):
    x = raw[fit_rows]
    center = x[:, :-1].mean((0, 1))
    scale = np.maximum(x[:, :-1].std((0, 1)), .10)
    x = (x - center)/scale
    now = (raw[eval_rows, 0] - center)/scale
    model = transform_factory(x[:, :-1].reshape(-1, x.shape[-1]))
    enc, dec = model
    result = []
    for u in range(x.shape[1]-1):
        previous, following = enc(x[:, u]), enc(x[:, u+1])
        cur = enc(now)
        train_delta = following - previous
        if shared_shift:
            train_delta = train_delta - train_delta.mean(0)
        delta = ridge(previous, train_delta, alpha).predict(cur)
        now = now + dec(cur + delta) - dec(cur)
        if shared_shift:
            now = now + (x[:, u+1] - x[:, u]).mean(0)
        result.append(now*scale + center)
    return np.stack(result, axis=1)


def forecast_external(raw, train, test, groups, factory, shared_shift=False):
    valid = selection(train, groups)
    use = train & ~valid
    choices = (1, 10, 100, 1000)
    internal = [rmse(external_forecast(raw, use, valid, factory, c, shared_shift), raw[valid, 1:]) for c in choices]
    index = int(np.argmin(internal))
    forecast = external_forecast(raw, train, test, factory, choices[index], shared_shift)
    return forecast, choices[index], internal[index]


def record_external(key, raw, test, groups, pred, opt, scores, arrays):
    target = raw[test, 1:]
    stats = [compact_scores(pred[:, i], target[:, i], groups[test]) for i in range(target.shape[1])]
    scores[key] = {"alpha": opt[0], "inner_rmse": opt[1], "groups_by_horizon": stats,
                   "macro_by_horizon": [float(np.mean(list(s.values()))) for s in stats]}
    arrays[key], arrays["test_groups"], arrays["measured"] = pred, groups[test], target


def ext_controls(targets, ext_out, ext_arrays):
    def raw(_):
        return (lambda v: v), (lambda v: v)

    def pca(train):
        model = PCA(n_components=min(RANK, len(train), train.shape[1]), svd_solver="full").fit(train)
        return model.transform, model.inverse_transform

    for name, (y, train, test, group) in targets.items():
        for key, factory in [("full_rna_ridge", raw), ("target_rna_pca", pca)]:
            pred, *opt = forecast_external(y, train, test, group, factory)
            record_external(key, y, test, group, pred, opt, ext_out[name], ext_arrays[name])
        x0 = y[test, 0:1]
        shift = (y[train, 1:] - y[train, 0:1]).mean(0)
        for key, pred in [("persistence", np.repeat(x0, y.shape[1]-1, axis=1)),
                          ("stage_displacement", x0 + shift),
                          ("train_stage_mean", np.broadcast_to(y[train, 1:].mean(0), y[test, 1:].shape))]:
            record_external(key, y, test, group, pred, [None, None], ext_out[name], ext_arrays[name])


def run(name, epochs, seeds, output):
    panel = ROOT / "data" / f"{name}.npz"
    with np.load(panel, allow_pickle=False) as data:
        x0, a0, group, split, genes = (data[k] for k in ("x", "a", "group", "split", "gene"))
        modality = str(data["modality"])
    train, dev, test = [split == sp for sp in ("train", "dev", "test")]
    x, center, scale = standardize(x0, train)
    a = standardize(a0, train)[0]
    anchors, wrong = anchor_pool(group[train])
    assert np.all(anchors != wrong)
    assert len(set(anchors)) == len(anchors) and set(anchors) == set(wrong)
    assert np.array_equal(group[train][anchors], group[train][wrong])
    eval_mask = np.random.default_rng(20261202).random(x.shape) < .30
    histories, forecasts = {}, {}
    metrics, errors = ridge_baselines(x, a, train, dev, test, group)
    result = {"epochs": epochs, "panel_sha256": digest(panel, "sha256"), "modality": modality,
              "model_rank": RANK, "seeds": seeds, "n_anchors10": len(anchors), "n_anchors_all": int(train.sum()),
              "snapshots": metrics, "arms": {}, "day6": histories}
    targets = {k: target_panel(p, genes, k) for k, p in EXTERNAL.items()} if name == "pbmc_transfer" else {}
    ext_out, ext_arrays = {k: {} for k in targets}, {k: {} for k in targets}
    ext_controls(targets, ext_out, ext_arrays)
    if name == "sctie":
        pred, target = direct_full(x, x0, group, center, scale)
        record_sctie("full_rna_shift", pred, target, histories, forecasts)
        record_sctie("persistence", x0[group == "4-2"].mean(0), target, histories, forecasts)
        record_sctie("stage4_train_mean", x0[group == "4-1"].mean(0), target, histories, forecasts)
        pca = PCA(n_components=RANK, svd_solver="full").fit(x[train])
        pred, target = source_forecast(x, x0, group, center, scale, pca.transform, pca.inverse_transform)
        record_sctie("rna_pca_shift", pred, target, histories, forecasts)
    output.mkdir(exist_ok=True)
    checkpoints = {}
    for config in ARMS:
        key, _, mode = config
        model_list, cross_list, dev_list, test_list, last = [], [], [], [], []
        for seed in seeds:
            model, aux = fit(x[train], a[train], group[train], config, seed, epochs)
            detail = {"seed": seed, "rna_weight_sha256": state_fingerprint(model),
                      "dev_rna_mask_rmse": float(np.sqrt(mask_error(model, x[dev], eval_mask[dev]).mean())),
                      "test_rna_mask_rmse": float(np.sqrt(mask_error(model, x[test], eval_mask[test]).mean()))}
            dev_list.append(detail["dev_rna_mask_rmse"])
            test_list.append(detail["test_rna_mask_rmse"])
            if aux:
                detail["dev_aux_mask_rmse"] = float(np.sqrt(mask_error(aux, a[dev], eval_mask[dev, :a.shape[1]]).mean()))
                detail["test_aux_mask_rmse"] = float(np.sqrt(mask_error(aux, a[test], eval_mask[test, :a.shape[1]]).mean()))
                detail["dev_cross_rmse"] = rmse(aux.decode(model.encode(x[dev])), a[dev])
                cross_list.append(aux.decode(model.encode(x[test])))
            if name == "sctie":
                pred, target = source_forecast(x, x0, group, center, scale, model.encode, model.decode)
                last.append(pred)
                detail["day6"] = {g: rmse(pred, target[i]) for i, g in enumerate(("6-1", "6-2"))}
            model_list.append(model)
            if targets:
                for var, value in model.state_dict().items():
                    checkpoints[f"{key}_{seed}_{var}"] = value.numpy().copy()
            result["arms"].setdefault(key, {"mode": mode, "per_seed": []})["per_seed"].append(detail)
        arm = result["arms"][key]
        arm.update(dev_rna_mask_rmse=float(np.mean(dev_list)), test_rna_mask_rmse=float(np.mean(test_list)))
        if cross_list:
            predicted = np.mean(cross_list, axis=0)
            arm["test_cross_rmse"] = compact_scores(predicted, a[test], group[test])
            arm["dev_cross_rmse"] = float(np.mean([d["dev_cross_rmse"] for d in arm["per_seed"]]))
            errors[key] = np.square(predicted-a[test]).mean(1)
        if name == "sctie":
            record_sctie(key, np.mean(last, axis=0), target, histories, forecasts)
        if targets:
            for target_name, (raw, fit_rows, held, groups) in targets.items():
                runs = [forecast_external(raw, fit_rows, held, groups, lambda _, m=m: (m.encode, m.decode))
                        for m in model_list]
                opt = [[r[1] for r in runs], float(np.mean([r[2] for r in runs]))]
                record_external(key, raw, held, groups, np.mean([r[0] for r in runs], axis=0),
                                opt, ext_out[target_name], ext_arrays[target_name])
        print(name, key, round(arm["dev_rna_mask_rmse"], 6), histories.get(key), arm.get("test_cross_rmse"), flush=True)
    r2, r4 = (result["arms"][k]["per_seed"] for k in ("P02", "P04"))
    assert [k["rna_weight_sha256"] for k in r2] == [k["rna_weight_sha256"] for k in r4]
    result["independent_rna_identical"] = True
    result["dev_selected_rna_mask"] = min(result["arms"], key=lambda k: result["arms"][k]["dev_rna_mask_rmse"])
    result["source_modalities_future"] = ext_out
    result["external_panels"] = {k: {"sha256": digest(EXTERNAL[k], "sha256"), "n_train": int(v[1].sum()),
                                    "n_test": int(v[2].sum()), "test_groups": sorted(set(v[3][v[2]]))}
                                 for k, v in targets.items()}
    for suffix, values in [("snapshot-errors", {"group": group[test], **errors}), ("day6", forecasts),
                           ("frozen-rna", checkpoints), *ext_arrays.items()]:
        if values:
            path = output / f"{name}-{suffix}.npz"
            np.savez_compressed(path, **values)
            result.setdefault("outputs", {})[path.name] = digest(path, "sha256")
    (output / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panels", nargs="*", default=["sctie", "pbmc", "bmmc", "pbmc_transfer", "dynavelo_motif"])
    parser.add_argument("--epochs", type=int, default=48)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--output", type=Path, default=ROOT / "evidence")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for dataset in args.panels:
        run(dataset, args.epochs, args.seeds, args.output)
