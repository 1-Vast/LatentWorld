"""A singleton ReusableWorld for held tracked-cell reporter forecasts."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
PULSES = HERE.parent / "pulses"
PREVIOUS = HERE.parents[1] / "2026-12-01-predictive-state"
sys.path[:0] = [str(PULSES), str(PREVIOUS)]
from check_schedule import window_rows
from run import scores
from reusable import PopulationState, ReusableWorld
from src.world.config import WorldConfig
from train import source

PATTERN = "1011010011110000101"
SEEDS = (7, 29)
MODES = ("paired", "end_only", "direct")
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def dump(p, x):
    p.write_text(json.dumps(x, indent=2, allow_nan=False) + "\n", encoding="utf8")


def rows(keys, complementary=False):
    name = "complement-panel.npz" if complementary else "panel.npz"
    pattern = "".join(str(1-int(k)) for k in PATTERN) if complementary else PATTERN
    with np.load(PULSES / name, allow_pickle=False) as panel:
        return np.vstack([window_rows(panel, k, pattern) for k in keys])


def tensor(values):
    return torch.as_tensor(values, dtype=torch.float32)


def world(seed):
    torch.manual_seed(seed)
    config = WorldConfig(genes=3, groups=3, latent=4, width=16, heads=2,
                         encoder_depth=1, decoder_depth=1, flow_depth=1, context_depth=1,
                         slots=2, action_dim=2, modality_dropout=0.)
    model = ReusableWorld(config)
    with torch.no_grad():
        for p in model.decoder.parameters():
            p.zero_()
        model.decoder.skip.weight[:, :3].copy_(torch.eye(3))
    model.freeze_representation()
    return model


def enc(model, scaled):
    return model.observe(source(scaled[:, None, :]))


def subset(s, index):
    return PopulationState(s.raw[index], s.valid[index], {})


def step(model, s, a, b=None):
    token = torch.stack((a, torch.zeros_like(a) if b is None else b), -1)[:, None, :]
    return model.step(s, token, reference=torch.zeros_like(token), n=1, steps=1,
                      noise=torch.zeros_like(s.raw))


def read(model, state):
    return model.readout(state)[:, 0]


def fit(mode, seed, x, actions, end, middle, length, callback=None):
    model = world(seed)
    center, spread = float(x.mean()), float(x.std())
    scaled = lambda v: tensor((v - center) / spread)
    y, act = scaled(end), tensor(actions)
    mid = None if middle is None else scaled(middle)
    assert (mid is not None) == (mode == "paired")
    with torch.no_grad():
        s0 = enc(model, scaled(x))
        s1 = enc(model, mid) if mid is not None else None
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad), lr=.002)
    rng = torch.Generator().manual_seed(348 + seed)
    for i in range(1, length + 1):
        idx = torch.randint(len(y), (64,), generator=rng)
        start = subset(s0, idx)
        a, b = act[idx].T
        if mode == "direct":
            end_pred = read(model, step(model, start, a, b))
        else:
            predicted = step(model, start, a)
            end_pred = read(model, step(model, predicted, b))
        loss = F.mse_loss(end_pred[:, :2], y[idx])
        if mode == "paired":
            measured = read(model, step(model, subset(s1, idx), b))[:, :2]
            loss = (loss + F.mse_loss(read(model, predicted), mid[idx]) + F.mse_loss(measured, y[idx])) / 3
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if callback and i in (100, 300):
            callback(i, model, center, spread)
    return model.eval(), center, spread


def estimate(model, center, spread, x, actions, mode, middle=None, perm=None):
    """The ordinary path has no endpoint or measured middle arguments."""
    with torch.no_grad():
        xscaled, act = tensor((x-center)/spread), tensor(actions)
        s0 = enc(model, xscaled)
        a,b = act.T
        out = lambda s: read(model, s).numpy().astype(float) * spread + center
        if mode == "direct":
            return {"open": out(step(model, s0, a, b))[:, :2]}
        predicted = step(model, s0, a)
        final = lambda m: out(step(model, m, b))[:, :2]
        result = dict(open=final(predicted), midpoint=out(predicted))
        if middle is None:
            return result
        observed = enc(model, tensor((middle - center) / spread))
        zero = PopulationState(torch.zeros_like(predicted.raw), predicted.valid, {})
        swapped = subset(predicted, perm)
        adjusted = swapped.raw.clone()
        adjusted[:, 0, :3] += (xscaled[:, 0] - xscaled[perm, 0])[:, None]
        result.update(reset=final(observed), wrong_real=final(subset(observed, perm)),
                      erased=final(zero), wrong_predicted=final(swapped),
                      swap_changes=final(PopulationState(adjusted, swapped.valid, {})))
        return result


def develop():
    tr, dev = rows((1,2)), rows((3,))
    log = {}
    def assess(i, model, c, s):
        p = estimate(model, c, s, dev[:, 5:8], dev[:, 2:4], "paired")["open"]
        log[i] = scores(dev[:, :5], p, dev[:, 11:13])
    fit("paired", 7, tr[:, 5:8], tr[:, 2:4], tr[:, 11:13], tr[:, 8:11], 300, assess)
    chosen = min(log, key=lambda i: (log[i]["macro"], i))
    rec = dict(selected_updates=chosen, development=log, code_sha256=sha(Path(__file__)),
               protocol_sha256=sha(HERE / "PROTOCOL.md"), panel_sha256=sha(PULSES / "panel.npz"))
    dump(HERE / "development.json", rec)
    print(chosen, [v["macro"] for v in log.values()], flush=True)


def permutation(info):
    perm = np.arange(len(info))
    for group in np.unique(info[:, :2], axis=0):
        ids = np.flatnonzero((info[:, :2] == group).all(1))
        perm[ids] = np.roll(ids, 1)
    assert (perm != np.arange(len(info))).all()
    np.testing.assert_array_equal(info[:, :4], info[perm, :4])
    return perm


def final():
    record = json.loads((HERE / "development.json").read_text())
    assert record["code_sha256"] == sha(Path(__file__))
    assert record["protocol_sha256"] == sha(HERE / "PROTOCOL.md")
    assert record["panel_sha256"] == sha(PULSES / "panel.npz")
    tr = rows((1,2,3))
    fits = {(mode, seed): fit(mode, seed, tr[:, 5:8], tr[:, 2:4], tr[:, 11:13],
                              tr[:, 8:11] if mode == "paired" else None, record["selected_updates"])
            for mode in MODES for seed in SEEDS}
    arrays, results, counts = {}, {}, {}
    baseline_archive = PULSES / "schedule-predictions.npz"
    for seq, name in enumerate(("original","complement")):
        v = rows((4,5), bool(seq))
        info, x, act, truth = v[:, :5], v[:, 5:8], v[:, 2:4], v[:, 11:13]
        perm = permutation(info)
        forecasts = {}
        for mode in MODES:
            seeds = []
            for seed in SEEDS:
                args = (*fits[mode, seed], x, act, mode)
                before = estimate(*args)
                poisoned = v.copy()
                poisoned[:, 8:] = np.nan
                echo = estimate(*fits[mode, seed], poisoned[:, 5:8], poisoned[:, 2:4], mode)
                np.testing.assert_array_equal(before["open"], echo["open"])
                pred = estimate(*args, middle=v[:, 8:11], perm=perm)
                np.testing.assert_array_equal(before["open"], pred["open"])
                seeds.append(pred)
                forecasts.update({f"{mode}_{seed}_{k}": val for k,val in pred.items()})
            forecasts.update({f"{mode}_{k}": (seeds[0][k]+seeds[1][k])/2 for k in seeds[0]})
        with np.load(baseline_archive,allow_pickle=False) as base:
            where = base["sequence"] == seq
            np.testing.assert_array_equal(base["info"][where], info)
            np.testing.assert_array_equal(base["truth"][where], truth)
            forecasts.update({f"prior_{k}": base[k][where] for k in ("open","reset","direct_ridge",
                             "direct_mlp","carry","swap_changes","slot_direct","pair_mean_change")})
        results[name] = {k: scores(info, val[:, :2], v[:,8:10] if k.endswith("midpoint") else truth)
                         for k,val in forecasts.items()}
        counts[name] = {int(r):len(info[info[:,0]==r]) for r in (4,5)}
        arrays.update({f"{name}_{k}": val for k,val in dict(info=info, initial=x, actual=truth,
                      actual_midpoint=v[:,8:11], permutation=perm, **forecasts).items()})
    archive = HERE / "predictions.npz"
    np.savez_compressed(archive, **arrays)
    deps = [PREVIOUS / "reusable.py", PREVIOUS / "train.py", PULSES / "run.py", PULSES / "check_schedule.py",
            PULSES / "panel.npz", PULSES / "complement-panel.npz", baseline_archive]
    source = PREVIOUS.parents[1] / "src/world"
    deps += sorted(source.glob("*.py"))
    root = PREVIOUS.parents[1]
    dump(HERE / "scores.json", dict(results=results, training_rows=len(tr), by_field=counts, device="local CPU",
         torch=torch.__version__, seeds=SEEDS, selected_updates=record["selected_updates"],
         archive_sha256=sha(archive), development_sha256=sha(HERE / "development.json"),
         dependencies={p.relative_to(root).as_posix():sha(p) for p in deps}))
    print({n:{k: round(v["macro"],5) for k,v in d.items() if not any(f"_{s}_" in k for s in SEEDS)}
           for n,d in results.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("develop", "final"))
    args = p.parse_args()
    (develop if args.stage == "develop" else final)()
