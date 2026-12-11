"""Compare measured-cut and unrolled supervision on the archived WM989 sister populations."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm, expm_frechet
from scipy.optimize import minimize


ORIGIN = np.full(4, .25)  # Fixed common reference in the training-cut quartile coordinates.
CDF = np.triu(np.ones((4, 3)))
DIRECTIONS = np.zeros((6, 4, 4))
for direction, (source, target) in enumerate(((0, 1), (1, 2), (2, 3), (1, 0), (2, 1), (3, 2))):
    DIRECTIONS[direction, source, target] = 1.
    DIRECTIONS[direction, source, source] = -1.
SUPERVISION = {"teacher": (.5, .5, 0.), "joint": (.5, .25, .25), "endpoint": (0., 0., 1.)}
UTILITY = {"both": [-.5, 0, .5, -.5, 0, .5], "axis1": [-1, 0, 1, 0, 0, 0],
           "axis2": [0, 0, 0, -1, 0, 1], "tradeoff": [-.5, 0, .5, .5, 0, -.5]}
ACTIONS = ("cis", "cocl2", "dabtram")
ROUTES = tuple(a + "to" + b for a in ACTIONS for b in ACTIONS if (a, b) != ("dabtram", "dabtram"))
RIDGE = .002


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def probabilities(cdf):
    return np.diff(cdf.reshape(-1, 2, 3), axis=-1, prepend=0., append=1.)


def checked_cdf(x):
    mass = probabilities(x)
    if not np.isfinite(mass).all() or np.any(mass < -1e-9):
        raise ValueError("Invalid CDF on eligible populations")
    return mass


def encode(levels, labels):
    codes = np.searchsorted(levels, labels)
    np.testing.assert_array_equal(levels[codes], labels)
    return codes


def balance(groups):
    levels, ix, n = np.unique(groups, return_counts=True, return_inverse=True)
    return 1. / (len(levels) * n[ix])


def matrices(rate):
    q = np.einsum("ar,rij->aij", rate.reshape(-1, 6), DIRECTIONS)
    return q, np.stack([expm(g) for g in q])


def prediction_loss(pred, truth, weights):
    delta = pred @ CDF - truth
    value = weights @ np.square(delta).mean(axis=1)
    grad = (2. / 3.) * weights[:, None] * (delta @ CDF.T)
    return value, grad


def objective(rate, weights, axis, cut_prefix, edge_prefix, suffix, cut_weight, edge_weight,
              cut_truth, edge_cut, end_truth):
    w01, w12, w02 = weights
    q, kernel = matrices(rate)
    dk = np.zeros_like(kernel)
    shared_mid = ORIGIN @ kernel
    dmid = np.zeros_like(shared_mid)
    value = RIDGE * np.mean(rate**2)

    if w01:
        cost, grad = prediction_loss(shared_mid[cut_prefix], cut_truth[:, axis], w01 * cut_weight)
        value += cost
        np.add.at(dmid, cut_prefix, grad)
    for strength, use_prediction in ((w12, False), (w02, True)):
        if not strength:
            continue
        state = shared_mid[edge_prefix] if use_prediction else edge_cut[:, axis]
        predicted = np.einsum("ni,nij->nj", state, kernel[suffix])
        cost, grad = prediction_loss(predicted, end_truth[:, axis], strength * edge_weight)
        value += cost
        for a in range(len(kernel)):
            used = suffix == a
            dk[a] += state[used].T @ grad[used]
        if use_prediction:
            np.add.at(dmid, edge_prefix, np.einsum("nj,nij->ni", grad, kernel[suffix]))
    dk += ORIGIN[None, :, None] * dmid[:, None, :]
    adjoint = np.stack([expm_frechet(g.T, ds, compute_expm=False) for g, ds in zip(q, dk)])
    grad_rate = np.einsum("aij,rij->ar", adjoint, DIRECTIONS).ravel()
    return value, grad_rate + 2. * RIDGE * rate / rate.size


def fit(training, check_gradient):
    fits, diagnostics, raw = {}, {}, {}
    nrate = 6 * len(ACTIONS)
    starts = (np.full(nrate, .1), np.random.default_rng(27138).uniform(.1, .9, nrate))
    for method, weights in SUPERVISION.items():
        axes, chosen_rates, final_cost, successful, iterations, choices = [], [], [], [], [], []
        for axis in range(2):
            args = (weights, axis, *training)
            if check_gradient:
                step = 1e-5
                x = starts[1]
                numeric = np.array([(objective(x + step*d, *args)[0] - objective(x - step*d, *args)[0])
                                    / (2*step) for d in np.eye(nrate)])
                np.testing.assert_allclose(objective(x, *args)[1], numeric, atol=2e-8, rtol=2e-5)
            candidates = [minimize(objective, x, args=args, jac=True, method="L-BFGS-B",
                            bounds=[(0., 4.)] * nrate,
                            options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-7, "maxls": 40})
                          for x in starts]
            eligible = [i for i, res in enumerate(candidates) if res.success and np.isfinite(res.fun)]
            if not eligible:
                raise RuntimeError(f"{method} axis {axis} optimizer failed: {[r.message for r in candidates]}")
            j = min(eligible, key=lambda i: candidates[i].fun)
            rate = candidates[j].x.reshape(-1, 6)
            q, k = matrices(rate)
            half = np.stack([expm(.5 * g) for g in q])
            np.testing.assert_allclose(half @ half, k, atol=1e-10)
            np.testing.assert_allclose(k.sum(-1), 1., atol=1e-10)
            if k.min() < -1e-10:
                raise ValueError("Invalid stochastic kernel")
            axes.append(k)
            chosen_rates.append(rate)
            final_cost.append([float(res.fun) for res in candidates])
            successful.append([bool(res.success) for res in candidates])
            iterations.append([int(res.nit) for res in candidates])
            choices.append(int(j))
        fits[method] = np.stack(axes, axis=1)  # action, axis, from-bin, to-bin
        raw[method + "_rates"] = np.stack(chosen_rates, axis=1)
        raw[method + "_kernels"] = fits[method]
        diagnostics[method] = dict(cost=final_cost, success=successful, iterations=iterations, selected=choices,
                                   upper_bounds=int(np.sum(raw[method + "_rates"] >= 4 - 1e-6)))
        for key in ("cost", "success", "iterations", "selected"):
            raw[method + "_" + key] = np.asarray(diagnostics[method][key])
    return fits, diagnostics, raw


def rollout(state, kernel):
    ends = np.einsum("nxi,axij->naxj", probabilities(state), kernel)
    return (ends @ CDF).reshape(len(state), len(kernel), 6)


def inputs(f, held, fold, library, clones, counts):
    if str(f["held"].item()) != held or int(f["fold"]) != fold:
        raise ValueError("Archive fold identity mismatch")
    levels = f["levels"]
    np.testing.assert_array_equal(levels, ACTIONS)
    tr, rs, re, te = (f[k] for k in ("train_source", "train_start", "train_end", "test_source"))
    routes = f["routes"]
    if set(routes) != set(ROUTES) - {held} or set(clones[te]) & set(clones[np.r_[tr, re]]):
        raise ValueError("Unexpected training support or a held clone in fitting")
    if len(np.unique(tr)) != len(tr) or len(np.unique(te)) != len(te) or not np.isin(rs, tr).all():
        raise ValueError("Cut register does not identify unique populations")
    np.testing.assert_array_equal(clones[rs], clones[re])
    np.testing.assert_array_equal(library[re], routes)
    np.testing.assert_array_equal(library[rs], [r.split("to")[0] for r in routes])
    np.testing.assert_array_equal(clones[te], f["clone"])
    np.testing.assert_array_equal(library[te], f["prefix"])
    np.testing.assert_array_equal(counts[te] // 3, f["test_K"])
    np.testing.assert_array_equal(counts[tr] // 3, f["train_K"])
    src = {n: i for i, n in enumerate(tr)}
    ix = np.array([src[n] for n in rs])
    cut, end = f["train_cut_cdf"], f["train_end_cdf"]
    mid_mass = checked_cdf(cut)
    checked_cdf(end)
    train = (encode(levels, library[tr]), encode(levels, library[rs]),
             encode(levels, np.array([r.split("to")[1] for r in routes])),
             balance(library[tr]), balance(routes), cut.reshape(-1, 2, 3),
             mid_mass[ix], end.reshape(-1, 2, 3))
    return levels, te, train


def forecasts(f, rot, fits, prefix):
    key = f"r{rot}_"
    state = {name: f[key + "cut_kernel_" + old] for name, old in
             (("wide", "wide"), ("marker16", "16"), ("matched16", "16_matched"), ("swap16", "16_swap"))}
    n = len(prefix)
    preds = {}
    for method, kernel in fits.items():
        first = ((ORIGIN @ kernel) @ CDF).reshape(len(kernel), 6)
        for mode, cut in {"open": first[prefix], **state}.items():
            preds[method + "_" + mode] = (cut, rollout(cut, kernel))
    previous = {"direct_open": "rawdirect_0", "direct_marker16": "rawdirect_16",
                "direct_wide": "affine_wide", "suffix_wide": "kernel_wide", "suffix_marker16": "kernel_16"}
    for name, old in previous.items():
        preds[name] = (f[key + "cut_" + old], f[key + "end_" + old])
    preds["template"] = (f[key + "cut_kernel_0"], f[key + "end_template_0"])
    preds["zero_change"] = (state["wide"], np.repeat(state["wide"][:, None, :], len(ACTIONS), axis=1))
    eligible = f["test_K"] > 0
    matched = f[key + "matched_K"] > 0
    for method, (cut, end) in preds.items():
        use = matched if method.endswith(("matched16", "swap16")) else eligible
        checked_cdf(cut[use])
        checked_cdf(end[use].reshape(-1, 6))
        if end.shape != (n, len(ACTIONS), 6):
            raise ValueError("Misaligned second-stage predictions")
    return preds, eligible, matched


def score_fold(f, held, fold, te, levels, library, clones, predictions, rot, rows, decisions):
    preds, eligible, matched = predictions
    pos = {g: i for i, g in enumerate(te)}
    measured = f[f"r{rot}_measured_cut"]
    checked_cdf(measured[eligible])
    strict = f["strict_edges"]
    actual = f["strict_truth"]
    checked_cdf(actual)
    a = levels.tolist().index(held.split("to")[1])
    np.testing.assert_array_equal(clones[strict[:, 0]], clones[strict[:, 1]])
    if not (library[strict[:, 1]] == held).all() or not (library[strict[:, 0]] == held.split("to")[0]).all():
        raise ValueError("Mismatched route in strict endpoint scoring")

    def record(ctx, src, other, method, metric, val):
        if not np.isfinite(val):
            raise ValueError(f"Nonfinite score in {ctx} for {method}/{metric}")
        members = (src,) if other < 0 else (src, other)
        i, j = (src, -1) if other < 0 else tuple(sorted(members))
        for g in members:
            rows.append((held, fold, rot, ctx, int(i), int(j), str(clones[g]), method, metric, float(val)))

    for k, (src, _) in enumerate(strict):
        i = pos[src]
        for method, (pc, pe) in preds.items():
            valid = matched if method.endswith(("matched16", "swap16")) else eligible
            if not valid[i]:
                continue
            dc = pc[i] - measured[i]
            de = pe[i, a] - actual[k]
            for metric, residual in (("cut", dc), ("endpoint", de), ("change", de - dc)):
                record(held, src, -1, method, metric, np.mean(residual**2))

    for key in sorted(k for k in f.files if k.endswith("_test") and "__" in k):
        ctx = key[:-5]
        left, right = ctx.split("__")
        prefix = left.split("to")[0]
        if held not in (left, right) or prefix != right.split("to")[0]:
            raise ValueError("Unexpected stored sister-pair context")
        a, b = [levels.tolist().index(r.split("to")[1]) for r in (left, right)]
        src, el, er = f[key].T
        it = np.array([pos[g] for g in src], dtype=int)
        if not ((library[src] == prefix).all() and (library[el] == left).all() and (library[er] == right).all()):
            raise ValueError("Sister labels are not the registered routes and cut")
        np.testing.assert_array_equal(clones[src], clones[el])
        np.testing.assert_array_equal(clones[src], clones[er])
        if len(np.unique(clones[src])) != len(src):
            raise ValueError("Duplicate clone in sister-pair context")
        truth = f[ctx + "_truth"]
        if truth.shape != (len(src), 6) or not np.isfinite(truth).all():
            raise ValueError("Invalid measured sister contrast")
        for method in [*preds, "random"]:
            valid = matched[it] if method.endswith(("matched16", "swap16")) else eligible[it]
            keep = np.flatnonzero(valid)
            if method != "random":
                pe = preds[method][1]
                predicted = pe[it, a] - pe[it, b]
                residual = predicted - truth
                for i in keep:
                    record(ctx, src[i], -1, method, "branch", np.mean(residual[i]**2))
                for i, j in combinations(keep, 2):
                    record(ctx, src[i], src[j], method, "clone_by_branch", np.mean((residual[i] - residual[j])**2))
            else:
                predicted = np.zeros_like(truth)
            for utility, w in UTILITY.items():
                diff, score = truth @ w, predicted @ w
                choose = np.where(np.abs(score) < 1e-10, .5, (score > 0.).astype(float))
                regret = np.maximum(diff, 0.) - choose * diff
                for i in keep:
                    record(ctx, src[i], -1, method, "regret_" + utility, regret[i])
                    decisions.append((held, fold, rot, ctx, int(src[i]), str(clones[src[i]]), method, utility,
                                      float(diff[i]), float(score[i]), float(choose[i]), float(regret[i])))


UNIT = ["held", "context", "clone", "cut_i", "cut_j"]


def reduce_units(physical):
    per_hold = physical.groupby(level=["held", "context", "clone"]).mean()
    per_context = per_hold.groupby(level=["context", "clone"]).mean()
    return per_hold, per_context, per_context.groupby(level="clone").mean()


def summarize(frame):
    results, comparisons = {}, {}
    for metric, subset in frame.groupby("metric"):
        # Only observed physical units enter this pivot. A pair has a row for each participant.
        units = subset.groupby([*UNIT, "method"]).value.mean().unstack("method")
        as_score = float if metric.startswith("regret_") else lambda x: float(np.sqrt(x))
        block, compared = {}, {}
        for method in units:
            physical = units[method].dropna()
            per_hold, per_context, by_clone = reduce_units(physical)
            by_held = per_hold.groupby(level=["held", "clone"]).mean().groupby(level="held").mean()
            block[method] = dict(value=as_score(by_clone.mean()), clones=len(by_clone), physical_rows=len(physical),
                                 by_context={k: as_score(v) for k, v in per_context.groupby(level="context").mean().items()},
                                 by_held={k: as_score(v) for k, v in by_held.items()})

        def compare(ref, test):
            if ref not in units or test not in units:
                return
            shared = units[[ref, test]].dropna()
            if not len(shared):
                return
            _, ctx, c = reduce_units(shared)
            dc = c[ref] - c[test]
            by_ctx = (ctx[ref] - ctx[test]).groupby(level="context").mean()
            compared[test + "_vs_" + ref] = dict(reference=as_score(c[ref].mean()), tested=as_score(c[test].mean()),
                mean_loss_reduction=float(dc.mean()), clones=len(c), physical_rows=len(shared),
                clone_wins=int((dc > 1e-12).sum()), clone_losses=int((dc < -1e-12).sum()),
                context_wins=int((by_ctx > 1e-12).sum()), contexts=len(by_ctx), by_context=by_ctx.to_dict())

        for mode, direct in (("open", "direct_open"), ("marker16", "direct_marker16"), ("wide", "direct_wide")):
            for method in ("joint", "endpoint"):
                compare("teacher_" + mode, method + "_" + mode)
            for ref in (direct, "zero_change", "template"):
                compare(ref, "joint_" + mode)
            if mode != "open":
                compare("suffix_" + mode, "joint_" + mode)
                compare("joint_open", "joint_" + mode)
            if metric.startswith("regret_"):
                compare("random", "joint_" + mode)
        for method in SUPERVISION:
            compare(method + "_swap16", method + "_matched16")
        results[metric], comparisons[metric] = block, compared
    return results, comparisons


def run(args):
    root, out = args.wm_run.resolve(), args.out.resolve()
    if out == root or root in out.parents:
        raise ValueError("Output must be separate from the frozen source archive")
    parent = json.loads((root / "summary.json").read_text(encoding="utf8"))
    if set(parent["held_routes"]) != set(ROUTES) or int(parent["folds"]) != 5:
        raise ValueError("Expected the eight 28-day routes and five global clone folds")
    with np.load(root / "cell_register.npz", allow_pickle=False) as registry:
        library, clones, counts, genes = (registry[k] for k in ("library", "clone", "count", "gene"))
    required_libraries = set(ROUTES) | set(ACTIONS)
    if not required_libraries <= set(library) <= required_libraries | {"dabtramtodabtram"}:
        raise ValueError("Unexpected RNA library register")
    hashes = {k: digest(root / k) for k in ("summary.json", "cell_register.npz")}
    out.mkdir(exist_ok=True, parents=True)
    rows, decisions, diagnostic, global_folds = [], [], {}, {}
    for held in ROUTES:
        target = out / held
        target.mkdir(exist_ok=True)
        for fold in range(5):
            name = f"{held}/fold_{fold}.npz"
            hashes[name] = digest(root / name)
            with np.load(root / name, allow_pickle=False) as f:
                levels, te, train = inputs(f, held, fold, library, clones, counts)
                for c in np.unique(clones[te]):
                    if global_folds.setdefault(str(c), fold) != fold:
                        raise ValueError("Held clone has more than one outer fold")
                np.testing.assert_array_equal(genes[f["panel"][16:]], f["score_gene"])
                donor = f["donor"]
                valid = donor >= 0
                if np.any(donor[valid] >= len(te)) or np.any(clones[te[valid]] == clones[te[donor[valid]]]):
                    raise ValueError("Invalid swapped clone")
                np.testing.assert_array_equal(library[te[valid]], library[te[donor[valid]]])
                fits, diag, saved = fit(train, check_gradient=(held == ROUTES[0] and fold == 0))
                diagnostic[name] = diag
                for k in ("train_source", "train_start", "train_end", "train_cut_cdf", "train_end_cdf", "routes",
                          "test_source", "strict_edges", "strict_truth", "clone", "prefix", "levels", "test_K",
                          "train_K", "donor", "axes", "thresholds", "panel", "score_gene", "cell_center"):
                    saved[k] = f[k]
                saved.update(held=held, fold=fold, origin=ORIGIN, train_cut_weight=train[3], train_endpoint_weight=train[4],
                             train_prefix_codes=train[0], train_edge_prefix_codes=train[1], train_suffix_codes=train[2])
                for k in f.files:
                    if k.endswith("_test") and "__" in k:
                        saved[k], saved[k[:-5] + "_truth"] = f[k], f[k[:-5] + "_truth"]
                for rot in range(3):
                    key = f"r{rot}_"
                    n = f["test_K"]
                    expected = np.zeros_like(n)
                    expected[valid] = np.minimum(n[valid], n[donor[valid]])
                    np.testing.assert_array_equal(expected, f[key + "matched_K"])
                    predictions = forecasts(f, rot, fits, encode(levels, library[te]))
                    saved[key + "measured_cut"] = f[key + "measured_cut"]
                    saved[key + "matched_K"] = expected
                    for method, (pc, pe) in predictions[0].items():
                        saved[key + "cut_" + method], saved[key + "end_" + method] = pc, pe
                    score_fold(f, held, fold, te, levels, library, clones, predictions, rot, rows, decisions)
            np.savez_compressed(out / name, **saved)
            print(f"{held} fold {fold} complete", flush=True)
    metrics = ["held", "fold", "rotation", "context", "cut_i", "cut_j", "clone", "method", "metric", "value"]
    frame = pd.DataFrame(rows, columns=metrics)
    frame.to_csv(out / "unit_losses.csv.gz", index=False)
    choices = ["held", "fold", "rotation", "context", "source", "clone", "method", "utility", "actual_difference",
               "predicted_difference", "choose_left", "regret"]
    pd.DataFrame(decisions, columns=choices).to_csv(out / "decisions.csv.gz", index=False)
    scores, comparisons = summarize(frame)
    # These unchanged forecasts also independently check rotations, strict endpoints, double differences and weighting.
    replay = {"direct_open": "rawdirect_0", "direct_wide": "affine_wide", "direct_marker16": "rawdirect_16",
              "suffix_wide": "kernel_wide", "suffix_marker16": "kernel_16"}
    for metric in ("cut", "endpoint", "change", "branch", "clone_by_branch"):
        for current, prior in replay.items():
            got = scores[metric][current]
            old = parent["scores"][metric][prior]
            np.testing.assert_allclose(got["value"], old["clone_rmse"], atol=1e-10, rtol=1e-10)
            if (got["clones"], got["physical_rows"]) != (old["clones"], old["physical_rows"]):
                raise ValueError("Archived baseline coverage does not replay")
    np.testing.assert_allclose(scores["clone_by_branch"]["joint_open"]["value"],
                               scores["clone_by_branch"]["zero_change"]["value"], atol=1e-12)
    summary = dict(source_sha256=hashes, script_sha256=digest(Path(__file__)), folds=5, held_routes=ROUTES,
                   origin="Fixed uniform RNA quartile reference. One physical mother pool. No untreated RNA series.",
                   fitting="Single action generator per axis shared across both 28-day stages; fixed training-cut coordinates.",
                   score_units="RMSE for distributional tasks, mean regret for utility. Positive paired loss reduction favors tested.",
                   verified_baseline_replays=len(replay) * 5, scores=scores, comparisons=comparisons, optimization=diagnostic)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wm-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
