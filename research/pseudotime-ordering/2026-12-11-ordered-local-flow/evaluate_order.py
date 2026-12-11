"""Replay the saved latent flow and score measured RNA, by held biological unit."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import expm

from joint_encoder import balance, fit_direct, summarize, swap_index, training_examples


def test_overlap(p):
    rows = np.flatnonzero(p.split[p.first] == "test")
    groups = []
    while len(rows):
        component = rows[:1]
        while True:
            indices = p.first[component]
            linked = (np.isin(p.pool[p.first[rows]], p.pool[indices]) |
                      np.isin(p.donor[p.first[rows]], p.donor[indices]))
            larger = rows[linked]
            if len(component) == len(larger):
                break
            component = larger
        idx = p.first[component]
        groups.append(dict(pools=np.unique(p.pool[idx]).tolist(), windows=len(component),
                           donors=len(np.unique(p.donor[idx]))))
        rows = rows[~np.isin(rows, component)]
    return groups


def propagate(state, hours, M):
    out = np.empty_like(state)
    for h in np.unique(hours):
        rows = hours == h
        out[rows] = state[rows] @ expm(h * M)
    return out


def assess(d, values, swaps, bad_end=None):
    cut, end, restart = values["cut_rna"], values["end"], values["restart"]
    measured = values["observed_rna"]
    true, true_cut = d["truth"], d["cut_truth"]
    change = true - true_cut
    updated = values["update"]
    own, peer, weight = swaps
    eligible = np.bincount(own, minlength=len(true)) > 0
    mse = lambda x: np.mean(np.square(x), axis=1)
    grouped = lambda x: np.where(eligible, np.bincount(own, weight * mse(x), minlength=len(true)), np.nan)
    loss = dict(open=mse(end - true), mid=mse(cut - true_cut), restart=mse(restart - true),
                updated=mse(updated - true), open_change=mse(end - cut - change),
                restart_change=mse(restart - measured - change),
                updated_change=mse(updated - (cut + measured) / 2 - change),
                donor_change=grouped((end - cut - change)[own] - (end - cut - change)[peer]),
                donor_end=grouped((end - true)[own] - (end - true)[peer]))
    if bad_end is not None:
        loss.update(swap_increment=grouped(bad_end - true[own]),
                    own_increment=np.where(eligible, loss["open"], np.nan))
    return loss


def score(d, M, head, swaps):
    s = np.eye(2)[np.where(d["study"] == "Cuomo", 0, 1)]
    x = np.c_[d["origin"], s]
    observed = np.c_[d["observed_cut"], s]
    cut = propagate(x, d["a"], M)
    end = propagate(cut, d["b"], M)
    restart = propagate(observed, d["b"], M)
    updated = propagate((cut + observed) / 2, d["b"], M)
    np.testing.assert_allclose(end, propagate(x, d["a"] + d["b"], M), atol=1e-10, rtol=1e-12)
    own, peer, _ = swaps
    wrong_cut = x[own] + (cut - x)[peer]
    wrong_end = propagate(wrong_cut, d["b"][own], M)
    read = lambda z, ref: (z[:, :head.shape[0]] - ref) @ head
    values = dict(cut_state=cut, final_state=end, end=read(end, d["end_ref"]),
                  cut_rna=read(cut, d["cut_ref"]), restart=read(restart, d["end_ref"]),
                  observed_rna=read(observed, d["cut_ref"]), update=read(updated, d["end_ref"]),
                  wrong_end=read(wrong_end, d["end_ref"][own]))
    return values, assess(d, values, swaps, values["wrong_end"])


def direct_checks(p):
    x, y, a, b, w = training_examples(p)
    i, j = p.first, p.second
    va = p.split[i] == "val"
    ha, hb = p.hours[i] / 24, p.hours[j] / 24
    direct, _, _ = fit_direct(x, a + b, y, w, p.xs[i[va]], (ha + hb)[va], p.yt[j[va]],
                              balance(p.pool[i[va]], p.donor[i[va]]))
    baseline = dict(end=direct(p.xs[i], ha + hb), cut_rna=direct(p.xs[i], ha),
                    restart=direct(p.xs[j], hb), observed_rna=direct(p.xs[j], np.zeros(len(i))))
    baseline["update"] = (baseline["end"] + baseline["restart"]) / 2
    sw = swap_index(p)
    actual = dict(truth=p.yt[j], cut_truth=p.ys[j])
    stage = {k: np.zeros_like(v) for k, v in baseline.items()}
    return ({"direct_" + k: v for k, v in baseline.items()},
            dict(direct=summarize(p, assess(actual, baseline, sw)),
                 stage=summarize(p, assess(actual, stage, sw))))


def verify(root):
    output = {}
    with (root / "scores.json").open() as handle:
        report = json.load(handle)
    for budget, info in report["budgets"].items():
        with np.load(root / (budget + ".npz"), allow_pickle=False) as d:
            verified = 0
            maxdiff = 0.0
            held = d["split"] == "test"
            w = balance(d["pool"][held], d["donor"][held])
            components = {"+".join(c["pools"]): {} for c in report["held_components"]}
            for arm in info["fit"]:
                M, head = d[arm + "_M"], d[arm + "_head"]
                cut = d[arm + "_cut_state"]
                end = np.stack([state @ expm(h * M) for state, h in zip(cut, d["b"])])
                z = (end[:, :head.shape[0]] - d["end_ref"]) @ head
                fine = np.stack([state @ expm(h * M / 2) @ expm(h * M / 2) for state, h in zip(cut, d["b"])])
                again = np.r_[
                    np.max(np.abs(d[arm + "_end"] - z)),
                    np.max(np.abs(end - fine)),
                    abs(float(np.sqrt(w @ np.mean((z[held] - d["truth"][held])**2, axis=1))) -
                        info["scores"][arm]["test"]["all"]["open"]),
                    abs(float(np.sqrt(w @ np.mean((z[held] - d[arm + "_cut_rna"][held] -
                                                   d["truth"][held] + d["cut_truth"][held])**2, axis=1))) -
                        info["scores"][arm]["test"]["all"]["open_change"])
                ]
                assert np.max(again) < 1e-10
                maxdiff = max(maxdiff, float(again.max()))
                change = z - d[arm + "_cut_rna"] - d["truth"] + d["cut_truth"]
                for component in report["held_components"]:
                    pools = component["pools"]
                    rows = held & np.isin(d["pool"], pools)
                    wc = balance(d["pool"][rows], d["donor"][rows])
                    components["+".join(pools)][arm] = dict(
                        open=float(np.sqrt(wc @ np.mean((z[rows] - d["truth"][rows])**2, axis=1))),
                        change=float(np.sqrt(wc @ np.mean(change[rows]**2, axis=1))))
                verified += len(cut)
        output[budget] = dict(replayed_states=verified, max_discrepancy=maxdiff,
                              test_component_scores=components)
    return output


if __name__ == "__main__":
    print(json.dumps(verify(Path(sys.argv[1])), indent=2))
