"""C1 and C2 use production module outputs as the fitting and deployment design."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src.world.transition import ProgramAnchoredTransition

K = 4
STATIC_NOISE, DYNAMIC_NOISE = .20, .45
SELF_GATE = np.array([.45, -.30, .50, -.25])
SELF_BIAS = np.array([.25, -.18, .12, .21])
NEAR_GATE = np.array([.55, .32, -.48, -.35])
NEAR_BIAS = np.array([-.15, .25, -.20, .08])
SELF_ENTRIES = list(itertools.combinations(range(K), 2))
NEAR_ENTRIES = list(itertools.combinations_with_replacement(range(K), 2))
N_SELF = len(SELF_ENTRIES)
N = N_SELF + len(NEAR_ENTRIES)
TRUTH = np.array([.80, -.52, .31, .46, -.67, .58, -.38, .61, -.72, .45, .33, .83, -.51, -.64, .37, .55])


def matrices(coeff):
    hs, hn = np.zeros((2, K, K))
    for mat, entries, values in ((hs, SELF_ENTRIES, coeff[:N_SELF]), (hn, NEAR_ENTRIES, coeff[N_SELF:])):
        for (i, j), value in zip(entries, values):
            mat[i, j] = mat[j, i] = value
    return hs, hn


def assign(model, coeff):
    hs, hn = matrices(coeff)
    model.self_program.copy_(torch.from_numpy(hs))
    model.neighbor_program.copy_(torch.from_numpy(hn))


def module():
    config = SimpleNamespace(latent=K, groups=K, action_dim=1, width=2, neighbors=2, spatial_effect=True)
    model = ProgramAnchoredTransition(config).double().eval()
    for p in model.parameters():
        p.zero_()
    hidden_at_unit = 1 / (1 + np.exp(-1))
    for gate, gains, offsets in ((model.self_action, SELF_GATE, SELF_BIAS), (model.neighbor_action, NEAR_GATE, NEAR_BIAS)):
        gate[0].weight[0, 0] = 1
        gate[2].weight[:, 0] = torch.from_numpy(np.r_[np.arctanh(gains), offsets] / hidden_at_unit)
    return model


def batch(seed, graphs, shifted=False):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(graphs, 12, K)) + rng.normal(scale=.40, size=(graphs, 1, K))
    coords = rng.uniform(-1, 1, size=(graphs, 12, 2))
    if shifted:
        x += np.array([.5, -.35, .6, -.45])
        coords *= np.array([2.2, .6])
    return {"x": x, "coords": coords, "valid": torch.ones((graphs, 12), dtype=torch.bool),
            "visible": rng.uniform(size=x.shape) >= .35, "noise": rng.normal(size=x.shape),
            "wrong_coords": np.stack([row[rng.permutation(len(row))] for row in coords])}


def independent_weights(coords):
    diff = coords[:, :, None, :] - coords[:, None, :, :]
    distance = np.sum(diff*diff, axis=-1)
    ids = np.arange(distance.shape[-1])
    distance[:, ids, ids] = np.inf
    cutoff = np.partition(distance, 1, axis=-1)[:, :, 1:2]
    adjacency = distance <= cutoff
    return adjacency / adjacency.sum(axis=-1, keepdims=True)


def target(data, coeff, static):
    hs, hn = matrices(coeff)
    w = independent_weights(data["coords"])
    x = data["x"]
    if static:
        visible = data["visible"]
        values = np.where(visible, x, 0)
        support = w @ visible
        neighbor = np.divide(w @ values, support, out=np.zeros_like(x), where=support > 0)
        return values @ hs + neighbor @ hn
    direct = x*SELF_GATE + SELF_BIAS
    sender = x*NEAR_GATE + NEAR_BIAS
    return x + direct + direct @ hs + (w @ sender) @ hn


def call(model, data, static=False, wrong_graph=False):
    x = torch.from_numpy(data["x"])
    coords = torch.from_numpy(data["wrong_coords"] if wrong_graph else data["coords"])
    if static:
        visible = torch.from_numpy(data["visible"])
        pred, w = model.predict_programs(x, visible, data["valid"], coords)
    else:
        action = x.new_ones(len(x), 1, 1)
        out = model(x, data["valid"], action, torch.zeros_like(action), coords=coords)
        pred, w = out["node_mean"], out["weights"]
    return pred.numpy(), w.numpy()


def probe(model, data, static=False, wrong_graph=False):
    assign(model, np.zeros(N))
    baseline, weights = call(model, data, static, wrong_graph)
    select = ~data["visible"] if static else np.ones_like(data["x"], dtype=bool)
    columns = []
    for direction in np.eye(N):
        assign(model, direction)
        predicted, _ = call(model, data, static, wrong_graph)
        columns.append((predicted-baseline)[select])
    return np.stack(columns, axis=1), baseline[select], select, weights


def least_squares(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def aligned_fit(xs, ys, xd, yd):
    return least_squares(np.vstack((xs/STATIC_NOISE, xd/DYNAMIC_NOISE)),
                         np.r_[ys/STATIC_NOISE, yd/DYNAMIC_NOISE])


def metrics(model, data, label, coeff, truth, wrong=False):
    assign(model, coeff)
    predicted, _ = call(model, data, wrong_graph=wrong)
    diff = predicted-label
    rmse = np.sqrt(np.mean(diff**2, axis=(1, 2)))
    group = np.sqrt(np.mean(diff.mean(axis=1)**2, axis=1))
    hs, hn = (m.numpy() for m in model.program_operators())
    fs, fn = matrices(truth)
    return {"node_rmse": float(rmse.mean()), "population_rmse": float(group.mean()),
            "node_rmse_graphs": rmse.tolist(), "population_rmse_graphs": group.tolist(),
            "self_operator_rmse": float(np.sqrt(np.mean((hs-fs)**2))),
            "neighbor_operator_rmse": float(np.sqrt(np.mean((hn-fn)**2)))}


def run_seed(seed):
    seeds = np.random.SeedSequence(seed).spawn(4)
    st, dt, sv, dv = (batch(s, n, out) for s, n, out in zip(seeds, [24, 3, 8, 12], [False, False, True, True]))
    model = module()
    xs, bs, keep_s, ws = probe(model, st, static=True)
    xd, bd, keep_d, wd = probe(model, dt)
    xw, bw, _, ww = probe(model, dt, wrong_graph=True)
    theta_s = target(st, TRUTH, True)[keep_s]
    ys = theta_s + STATIC_NOISE*st["noise"][keep_s] - bs
    static_fit = least_squares(xs, ys)
    assign(model, TRUTH)
    static_ref, _ = call(model, sv, static=True)
    dynamic_ref, _ = call(model, dv)
    independent_errors = {
        "static_truth": float(np.max(np.abs((static_ref - target(sv, TRUTH, True))[~sv["visible"]]))),
        "dynamic_truth": float(np.max(np.abs(dynamic_ref - target(dv, TRUTH, False)))),
        "weights": max(float(np.max(np.abs(w-independent_weights(d["coords"])))) for w,d in ((ws,st),(wd,dt))),
        "wrong_graph_weights": float(np.max(np.abs(ww-independent_weights(dt["wrong_coords"]))))}
    assert max(independent_errors.values()) < 1e-12
    assert np.array_equal(np.sort(wd.sum(1), axis=1), np.sort(ww.sum(1), axis=1))
    assert np.max(np.abs(ww-wd)) > .1
    missing = ~sv["visible"]
    assign(model, static_fit)
    static_fit_check, _ = call(model, sv, static=True)
    static_recovery = float(np.sqrt(np.mean((static_fit_check[missing]-static_ref[missing])**2)))
    levels = {}
    for t in (0, .25, .5, .75, 1):
        truth = TRUTH.copy()
        truth[N_SELF:] *= 1-2*t
        y_train = (target(dt, truth, False) + DYNAMIC_NOISE*dt["noise"])[keep_d]
        yd = y_train - bd
        shared = aligned_fit(xs, ys, xd, yd)
        dyn = least_squares(xd, yd)
        static_partial = np.column_stack((xs, np.zeros_like(xs[:, N_SELF:])))
        dynamic_partial = np.column_stack((xd[:, :N_SELF], np.zeros_like(xd[:, N_SELF:]), xd[:, N_SELF:]))
        partial = aligned_fit(static_partial, ys, dynamic_partial, yd)
        partial_endpoint = np.r_[partial[:N_SELF],partial[N:]]
        coefficients = {"fully_shared": shared, "frozen_static": static_fit, "dynamic_only": dyn,
                        "separate_both_tasks": dyn.copy(), "only_self_shared": partial_endpoint}
        if t == 0:
            perm = np.array([2,0,3,1])
            hs, hn = [mat[perm][:,perm] for mat in matrices(shared)]
            permuted = [hs[i,j] for i,j in SELF_ENTRIES] + [hn[i,j] for i,j in NEAR_ENTRIES]
            coefficients.update({
                "zero_interactions": np.zeros(N),
                "refit_self_only": np.r_[least_squares(xd[:, :N_SELF], yd), np.zeros(N-N_SELF)],
                "refit_neighbors_only": np.r_[np.zeros(N_SELF), least_squares(xd[:, N_SELF:], yd)],
                "permuted_operators": np.array(permuted),
                "wrong_graph_frozen": shared,
                "wrong_graph_refit": least_squares(xw, y_train-bw),
                "dynamic_correct_fit_wrong_graph": dyn})
        ytest = target(dv, truth, False)
        levels[str(t)] = {method: metrics(model, dv, ytest, coeff, truth, "wrong_graph" in method)
                          for method, coeff in coefficients.items()}
    inputs_hash = hashlib.sha256()
    for d in (st, dt, sv, dv):
        for key in ("x","coords","visible","noise","wrong_coords"):
            inputs_hash.update(d[key].tobytes())
    return {"seed": seed, "data_sha256": inputs_hash.hexdigest(), "oracle_max_errors": independent_errors,
            "static_heldout_hidden_rmse": static_recovery, "ranks": [int(np.linalg.matrix_rank(x)) for x in (xs,xd,xw)],
            "design_rows": [int(len(x)) for x in (xs,xd)], "levels": levels}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE / "results.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with torch.no_grad():
        seeds = [run_seed(seed) for seed in range(19031,19037)]
    summary = {level: {method: {metric: float(np.mean([s["levels"][level][method][metric] for s in seeds]))
                                for metric in ("node_rmse","population_rmse","self_operator_rmse","neighbor_operator_rmse")}
                       for method in methods} for level, methods in seeds[0]["levels"].items()}
    files = [Path(__file__), HERE / "PROTOCOL.md", ROOT / "src/world/transition.py", ROOT / "src/world/relations.py"]
    result = {"config": {"programs":K,"static_train_graphs":24,"dynamic_train_graphs":3,"static_test_graphs":8,
                         "dynamic_test_graphs":12,"nodes_per_graph":12,"static_noise_sd":STATIC_NOISE,"dynamic_noise_sd":DYNAMIC_NOISE},
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
              "runtime": {"python": sys.version.split()[0],"numpy":np.__version__,"torch":torch.__version__},
              "true_static_operators": [m.tolist() for m in matrices(TRUTH)], "summary":summary, "seeds":seeds}
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    for t, arms in summary.items():
        print(t, {method: round(arms[method]["node_rmse"],5) for method in ("fully_shared","dynamic_only","frozen_static","only_self_shared")})


if __name__ == "__main__":
    main()
