"""Fit the post-hoc EKAR metric in the coordinates of frozen-specification future queries."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

import ekar_flow as base


def response_distances(mid, rates, groups, days, valid):
    # A plan's constant offset is common to every cell and cancels between strata.
    # Keep plan and horizon as different axes. Quantile of a projection must be
    # computed from projected cells, not from the marginal latent quantiles.
    h = base.tt(base.H+1)
    projection = torch.expm1(-rates[:, None, :] * h[None, :, None])
    response = torch.einsum("nz,ahz->nah", mid, projection)
    required = sorted({s for k in valid for s in base.PAIRS[k]})
    profiles = base.latent_profiles(response, groups, days, required)
    return torch.stack([(profiles[base.PAIRS[k][0]]-profiles[base.PAIRS[k][1]]).square().mean((0,2))
                        for k in valid])


def fit(d, old):
    days = np.unique(d["day"])
    np.testing.assert_array_equal(days, old["training_dates"])
    np.testing.assert_array_equal(d["source_row"], old["training_source_rows"])
    np.testing.assert_array_equal(old["pair_ids"], base.PAIRS)
    b = d["blocks"]
    x, truth = b[:, :3], (b[:, 23:]-b[:, 22:23])/old["scale"]
    groups, _, cross, target = base.distance_targets(d, base.groups(x, old["cutoffs"]), truth)
    np.testing.assert_allclose(cross, old["cross_arm"], rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(target, old["target"], rtol=1e-12, atol=1e-12, equal_nan=True)
    valid = np.flatnonzero(np.isfinite(old["target"]))
    goal = base.tt(old["target"][valid])
    start = base.tt((x-old["center"])/old["scale"])
    prefix = base.tt((b[:, 3:23]-x[:, 2:3])/old["scale"])
    delta, wt = base.tt(truth), base.tt(base.weights(d))
    pretime, posttime = base.tt(np.arange(1, 21)), base.tt(np.arange(1, 9))
    E = base.tt([[.15, -.25], [.20, -.15], [.45, .45]]).requires_grad_()
    mu = base.tt([[0., 0.], [-.5, -.25]]).requires_grad_()
    raw = base.tt([[-3.5, -1.5], [-3., -1.]]).requires_grad_()
    opt = torch.optim.Adam([E, mu, raw], lr=.025)
    trace = []
    saved = {}
    for step in range(base.EPOCHS):
        opt.zero_grad()
        k = base.rates(raw)
        z0 = start @ E
        pre = base.flow(z0, mu[0], k[0], pretime)
        mid = pre[:, -1]
        after = base.flow(mid, mu[d["arm"]][:, None], k[d["arm"]][:, None], posttime)
        prefix_loss = wt @ ((pre-z0[:, None]).sum(2)-prefix).square().mean(1)
        suffix_loss = wt @ ((after-mid[:, None]).sum(2)-delta).square().mean(1)
        geom = base.tt(0.)
        if len(valid):
            by_arm = response_distances(mid, k, groups, days, valid)
            geom = (by_arm.amax(1)-goal).square().mean()/goal.square().mean().clamp_min(.01)
            if step == 0:
                saved["response_initial_distance_by_arm"] = by_arm.detach().numpy().copy()
        if step == 0:
            np.testing.assert_allclose([prefix_loss.item(),suffix_loss.item()],
                                       old["plain_trace"][0,:2], rtol=1e-10, atol=1e-12)
        (prefix_loss+suffix_loss+geom).backward()
        opt.step()
        trace.append([prefix_loss.item(),suffix_loss.item(),geom.item()])
    with torch.no_grad():
        k = base.rates(raw)
        mid = base.flow(start@E, mu[0], k[0], pretime[-1:])[:, 0]
        if len(valid):
            saved["response_final_distance_by_arm"] = response_distances(mid,k,groups,days,valid).numpy()
        saved.update(response_E=E.detach().numpy(), response_mu=mu.detach().numpy(),
                     response_k=k.numpy(), response_trace=np.asarray(trace), response_valid_pairs=valid)
    return saved


def evaluate(data, weights, archived):
    # The existing inference routine labels its second field "metric". Feed the
    # new field into that slot and rename its outputs before restoring the old one.
    query = dict(weights)
    for k in ("E","mu","k"):
        query["metric_"+k] = weights["response_"+k]
    replay, methods = base.predictions(data, query)
    p = {k: archived[k] for k in archived.files}
    for k,v in replay.items():
        if k.startswith("metric_"):
            p["response_"+k[len("metric_"):]] = v
        elif v.dtype.kind in "fc":
            np.testing.assert_allclose(v,p[k],rtol=1e-12,atol=1e-12)
        else:
            np.testing.assert_array_equal(v,p[k])
    all_methods = {k[:-len("_arm_delta")]:v for k,v in p.items() if k.endswith("_arm_delta")}
    assert set(all_methods) == set(methods) | {"response_"+r for r in ("open","swap","skip","update")}
    return p, base.summarize(data, p, all_methods)


def main(args):
    torch.set_num_threads(1)
    old = json.loads((args.run/"summary.json").read_text(encoding="utf8"))
    if base.sha(Path(base.__file__)) != old["script_sha256"]:
        raise ValueError("Source inference code differs from the original EKAR run")
    source_path = args.panels/"dose10.npz"
    if base.sha(source_path) != old["panel_sha256"]["dose10"]:
        raise ValueError("Source panel differs from the original run")
    source,_ = base.load(source_path)
    days = np.unique(source["day"])
    args.out.mkdir(exist_ok=True,parents=True)
    report = dict(design="Post-hoc future-response metric, unchanged 14-parameter flow and training supervision.",
                  source_summary_sha256=base.sha(args.run/"summary.json"), script_sha256=base.sha(Path(__file__)),
                  panel_sha256=old["panel_sha256"], source_support=old["source_support"], fits={},test={},macro={})
    for day in days:
        folder = "held_"+day
        src = args.run/folder/"weights.npz"
        if base.sha(src) != old["fits"][day]["weights_sha256"]:
            raise ValueError(f"Original weights mismatch for {day}")
        with np.load(src,allow_pickle=False) as f:
            weights = {k:f[k] for k in f.files}
        weights.update(fit(base.subset(source,source["day"] != day),weights))
        dest = args.out/folder
        dest.mkdir(exist_ok=True)
        np.savez_compressed(dest/"weights.npz", **weights)
        report["fits"][day] = dict(old["fits"][day], original_weights_sha256=base.sha(src),
            weights_sha256=base.sha(dest/"weights.npz"), epochs=base.EPOCHS)
    for dose in ("dose10","dose1"):
        if dose == "dose10":
            data = source
        else:
            path = args.panels/"dose1.npz"
            if base.sha(path) != old["panel_sha256"][dose]:
                raise ValueError("Transfer panel differs from the original run")
            data,_ = base.load(path)
        rows = {}
        for day in days:
            folder = "held_"+day
            filename = dose+"_predictions.npz"
            origin = args.run/folder/filename
            if base.sha(origin) != old["test"][dose][day]["prediction_sha256"]:
                raise ValueError(f"Original prediction archive mismatch for {dose}/{day}")
            with np.load(args.out/folder/"weights.npz",allow_pickle=False) as w, np.load(origin,allow_pickle=False) as archive:
                p, row = evaluate(base.subset(data,data["day"] == day), w, archive)
            dest = args.out/folder/filename
            np.savez_compressed(dest,**p)
            row["prediction_sha256"] = base.sha(dest)
            rows[day] = row
        report["test"][dose] = rows
        keys = ("change_rmse","quantile_rmse","shared_branch_rmse","factual_branch_rmse")
        report["macro"][dose] = {m:{k:float(np.mean([r["scores"][m][k] for r in rows.values()]))
                                    for k in keys} for m in rows[days[0]]["scores"]}
        for m, scores in old["macro"][dose].items():
            for k in keys:
                np.testing.assert_allclose(report["macro"][dose][m][k], scores[k], rtol=1e-12,atol=1e-12)
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("panels","run","out"):
        parser.add_argument("--"+arg,type=Path,required=True)
    main(parser.parse_args())
