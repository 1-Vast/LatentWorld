"""Test a state-dependent transition against the frozen WM989 route-and-clone benchmark."""
import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.linalg import expm
from scipy.optimize import minimize_scalar


RANK = np.array([-1., -1. / 3., 1. / 3., 1.])
GRID = np.linspace(-.9, .9, 13)
GRID[len(GRID) // 2] = 0.
PENALTY = .002
MODELS = ("constant", "static", "feedback")
BUDGETS = {"zero": "0", "marker16": "16", "wide": "wide",
           "matched16": "16_matched", "swap16": "16_swap"}
SOURCE_SHA = "9f138c7bdeec5b45ae2e81b872ce414b5930aa8c37efb4ffe0310371f4f7f661"
SCORER_SHA = "6c6b9368190f85d389bde4fdc65e2f89c0ae9999db610710826af6c18b10142b"
DEFAULT_SCORER = (Path(__file__).resolve().parents[1] /
                  "2026-12-11-drug-rollout-supervision" / "wm_rollout.py")


def direction(q):
    """Derivative of Q when up-rates scale by 1+g and down-rates by 1-g."""
    change = np.triu(q, 1) - np.tril(q, -1)
    return change - np.diag(change.sum(axis=1))


def advance(p, q, dq, beta, model, duration=1.):
    if beta == 0. or model == "constant":
        return p @ expm(duration * (q + beta * dq))
    if model not in ("static", "feedback"):
        raise ValueError(f"Unknown model {model}")
    entry = p @ RANK

    def velocity(_, packed):
        current = packed.reshape(p.shape)
        gate = current @ RANK if model == "feedback" else entry
        return (current @ q + (beta * gate)[:, None] * (current @ dq)).ravel()

    sol = solve_ivp(velocity, (0., duration), p.ravel(), method="DOP853",
                    t_eval=[duration], rtol=2e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.y[:, -1].reshape(p.shape)


def check_mass(p):
    if not np.isfinite(p).all() or np.any(p < -1e-9):
        raise ValueError("Invalid four-bin mass")
    np.testing.assert_allclose(p.sum(axis=-1), 1., rtol=0, atol=1e-9)


def structural_checks():
    p = np.array([[.94, .03, .02, .01], [.10, .22, .35, .33], [.02, .04, .05, .89]])
    rates = np.array([.75, .37, 1.30, .20, 1.10, .64])
    raw = np.diag(rates[:3], 1) + np.diag(rates[3:], -1)
    q = raw - np.diag(raw.sum(axis=1))
    dq = direction(q)
    beta = .7
    fixed = p @ expm(q)
    for model in MODELS:
        np.testing.assert_allclose(advance(p, q, dq, 0., model), fixed, atol=1e-12)
    static = advance(p, q, dq, beta, "static")
    exact = np.stack([row @ expm(q + beta * (row @ RANK) * dq) for row in p])
    np.testing.assert_allclose(static, exact, atol=1e-8, rtol=0)
    moving = advance(p, q, dq, beta, "feedback")
    mid = advance(p, q, dq, beta, "feedback", .5)
    two_halves = advance(mid, q, dq, beta, "feedback", .5)
    check_mass(moving)
    check_mass(static)
    np.testing.assert_allclose(two_halves, moving, atol=1e-8, rtol=0)
    gap = float(np.max(np.abs(static - moving)))
    if gap < 1e-4:
        raise ValueError("The illustrative state gate was not distinguishable from freezing it")
    return dict(half_composition_max_abs=float(np.max(np.abs(two_halves - moving))),
                static_exact_max_abs=float(np.max(np.abs(static - exact))),
                feedback_static_max_abs=gap)


def fit_beta(p, y, w, q, dq, model, cdf):
    def loss(beta):
        residual = advance(p, q, dq, beta, model) @ cdf - y
        return float(w @ np.square(residual).mean(axis=1) + PENALTY * beta**2)

    values = np.array([loss(b) for b in GRID])
    best = int(np.argmin(values))
    low, high = GRID[max(0, best-1)], GRID[min(len(GRID)-1, best+1)]
    refined = minimize_scalar(loss, bounds=(low, high), method="bounded",
                              options={"xatol": 1e-5, "maxiter": 40})
    if not refined.success or not np.isfinite(np.r_[values, refined.fun]).all():
        raise RuntimeError(f"Scalar optimization failed for {model}")
    choices = [(GRID[best], values[best]), (0., values[len(GRID)//2]), (refined.x, refined.fun)]
    minimum = min(cost for _, cost in choices)
    beta, cost = min((pair for pair in choices if pair[1] <= minimum + 1e-12),
                     key=lambda pair: abs(pair[0]))
    return beta, cost, values


def calibrate(f, training, wm):
    suffix, p, y = training[2], training[6], training[7]
    base = np.stack([f[f"a{a}_generator"] for a in range(len(wm.ACTIONS))])
    shape = (len(MODELS), *base.shape[:2])
    beta, cost = np.empty(shape), np.empty(shape)
    curve = np.empty((*shape, len(GRID)))
    support = np.empty(base.shape[:2], dtype=int)
    for a in range(len(wm.ACTIONS)):
        mask = suffix == a
        w = wm.balance(f["routes"][mask])
        for axis, q in enumerate(base[a]):
            x, target = p[mask, axis], y[mask, axis]
            dq = direction(q)
            fixed = x @ expm(q)
            residual = fixed @ wm.CDF - target
            rates = np.r_[np.diag(q, 1), np.diag(q, -1)]
            fixed_loss = w @ np.square(residual).mean(axis=1)
            np.testing.assert_allclose(fixed_loss + .002 * np.mean(rates**2),
                                       f[f"a{a}_loss"][axis], atol=1e-9, rtol=1e-8)
            support[a, axis] = len(x)
            for m, model in enumerate(MODELS):
                b, v, scores = fit_beta(x, target, w, q, dq, model, wm.CDF)
                np.testing.assert_allclose(scores[len(GRID)//2], fixed_loss, atol=1e-12)
                beta[m, a, axis], cost[m, a, axis], curve[m, a, axis] = b, v, scores
    return base, beta, cost, curve, support


def all_forecasts(cuts, base, beta, wm):
    # All arms consume the same cached cut, including across repeated rotations.
    combined = np.concatenate(list(cuts.values()))
    valid = np.isfinite(combined).all(axis=1)
    unique, inverse = np.unique(combined[valid], axis=0, return_inverse=True)
    p = wm.checked_cdf(unique)
    result = {k: {} for k in cuts}
    half_error = 0.
    for m, model in enumerate(MODELS):
        endpoint = np.empty((len(p), len(wm.ACTIONS), 2, 3))
        for a, axes in enumerate(base):
            for axis, q in enumerate(axes):
                x = p[:, axis]
                dq, b = direction(q), beta[m, a, axis]
                final = advance(x, q, dq, b, model)
                check_mass(final)
                endpoint[:, a, axis] = final @ wm.CDF
                if model == "feedback":
                    mid = advance(x, q, dq, b, model, .5)
                    composed = advance(mid, q, dq, b, model, .5)
                    half_error = max(half_error, float(np.max(np.abs(composed-final))))
                    np.testing.assert_allclose(composed, final, atol=1e-7, rtol=0)
        flat = np.full((len(combined), len(wm.ACTIONS), 6), np.nan)
        flat[valid] = endpoint.reshape(len(p), len(wm.ACTIONS), 6)[inverse]
        offset = 0
        for key, cut in cuts.items():
            result[key][model] = flat[offset:offset+len(cut)]
            offset += len(cut)
    return result, half_error


def wide_donors(prefix, clone, count):
    """Cycle clone IDs only within the same prefix and positive, exactly equal K."""
    donor = np.full(len(clone), -1, dtype=int)
    for action in np.unique(prefix):
        for k in np.unique(count[(prefix == action) & (count > 0)]):
            ids = np.flatnonzero((prefix == action) & (count == k))
            if len(ids) < 2:
                continue
            if len(np.unique(clone[ids])) != len(ids):
                raise ValueError("Duplicate clone in a same-prefix cut register")
            ordered = ids[np.argsort(clone[ids], kind="stable")]
            donor[ordered] = np.roll(ordered, 1)
    return donor


def score_predictions(f, held, fold, levels, te, library, clones, base, beta, wm, rows, decisions):
    cuts = {(rot, label): f[f"r{rot}_cut_kernel_{old}"]
            for rot in range(3) for label, old in BUDGETS.items()}
    forecasts, half_error = all_forecasts(cuts, base, beta, wm)
    count, donor = f["test_K"], f["donor"]
    eligible, has_donor = count > 0, donor >= 0
    if np.any(donor[has_donor] >= len(te)):
        raise ValueError("Invalid archived marker donor")
    np.testing.assert_array_equal(library[te[has_donor]], library[te[donor[has_donor]]])
    if np.any(clones[te[has_donor]] == clones[te[donor[has_donor]]]):
        raise ValueError("Marker exchange requires a different clone")
    matched_k = np.zeros_like(count)
    matched_k[has_donor] = np.minimum(count[has_donor], count[donor[has_donor]])
    wide_donor = wide_donors(library[te], clones[te], count)
    wide_support = wide_donor >= 0
    saved = {"wide_donor": wide_donor, "marker_donor": donor, "matched_K": matched_k}
    for rot in range(3):
        key = f"r{rot}_"
        np.testing.assert_array_equal(f[key+"matched_K"], matched_k)
        group = {}
        for label, old in BUDGETS.items():
            cut = cuts[rot, label]
            ok = matched_k > 0 if label in ("matched16", "swap16") else eligible
            wm.checked_cdf(cut[ok])
            if label == "zero":
                np.testing.assert_allclose(cut, f["prior"][wm.encode(levels, library[te])])
            saved[key+"cut_"+label] = cut
            group["fixed_"+label] = (cut, f[key+"end_kernel_"+old])
            for model, endpoints in forecasts[rot, label].items():
                group[model+"_"+label] = (cut, endpoints)
            if label in ("zero", "marker16", "wide"):
                for name, prev in (("direct", "affine"), ("template", "template"),
                                   ("persist", "persist")):
                    group[name+"_"+label] = (cut, f[key+"end_"+prev+"_"+old])
                if label != "wide":
                    group["rawdirect_"+label] = (cut, f[key+"end_rawdirect_"+old])
        for name, (_, endpoint) in group.items():
            saved[key+"end_"+name] = endpoint
        wm.score_fold(f, held, fold, te, levels, library, clones,
                      (group, eligible, matched_k > 0), rot, rows, decisions)
        # The wide swap uses the archived recipient/donor wide forecasts directly.
        # Restrict the physical pair construction before calculating double differences.
        subgroup = {}
        idx = np.maximum(wide_donor, 0)
        for model in ("fixed", "static", "feedback", "direct"):
            c, e = group[model+"_wide"]
            subgroup[model+"_matchedwide"] = (c, e)
            subgroup[model+"_swapwide"] = (c[idx], e[idx])
        extra_rows, extra_decisions = [], []
        wm.score_fold(f, held, fold, te, levels, library, clones, (subgroup, wide_support, wide_support),
                      rot, extra_rows, extra_decisions)
        rows.extend(row for row in extra_rows if row[7] != "random")
        decisions.extend(row for row in extra_decisions if row[6] != "random")
    return saved, half_error


def comparisons(frame, wm):
    pairs = []
    for label in ("zero", "marker16", "wide"):
        refs = ["fixed", "static", "constant", "direct", "template", "persist"]
        if label != "wide":
            refs += ["rawdirect"]
        pairs.extend((ref+"_"+label, "feedback_"+label) for ref in refs)
        pairs.extend([("fixed_"+label, "static_"+label), ("random", "feedback_"+label)])
        if label != "zero":
            pairs.append(("feedback_zero", "feedback_"+label))
    for model in ("fixed", *MODELS):
        pairs.append((model+"_swap16", model+"_matched16"))
    for model in ("fixed", "static", "feedback", "direct"):
        pairs.append((model+"_swapwide", model+"_matchedwide"))
    out = {}
    for metric, block in frame.groupby("metric"):
        units = block.groupby([*wm.UNIT, "method"]).value.mean().unstack("method")
        report = {}
        value = float if metric.startswith("regret_") else lambda v: float(np.sqrt(v))
        for ref, tested in pairs:
            if ref not in units or tested not in units:
                continue
            common = units[[ref, tested]].dropna()
            if common.empty:
                continue
            _, ctx, c = wm.reduce_units(common)
            gain = c[ref]-c[tested]
            context = (ctx[ref]-ctx[tested]).groupby(level="context").mean()
            wins = int((context > 1e-12).sum())
            report[tested+"_vs_"+ref] = dict(
                reference=value(c[ref].mean()), tested=value(c[tested].mean()),
                mean_loss_reduction=float(gain.mean()), clone_wins=int((gain > 1e-12).sum()),
                clone_losses=int((gain < -1e-12).sum()), clones=len(c), physical_rows=len(common),
                context_wins=wins, contexts=len(context), by_context=context.to_dict(),
                passes=bool(gain.mean() > 1e-12 and 2*wins > len(context)))
        out[metric] = report
    return out


def run(root, out, scorer):
    if out == root or root in out.parents:
        raise ValueError("Outputs require a directory outside the frozen input archive")
    if sha256(scorer.read_bytes()).hexdigest() != SCORER_SHA:
        raise ValueError("Expected the frozen WM989 rollout scorer")
    spec = importlib.util.spec_from_file_location("wm_rollout", scorer)
    wm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wm)
    names = [f"{held}/fold_{i}.npz" for held in wm.ROUTES for i in range(5)]
    hashes = {name: wm.digest(root/name) for name in ["cell_register.npz", "summary.json", *names]}
    signature = sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if signature != SOURCE_SHA:
        raise ValueError("The input hash manifest differs from the published 42-artifact WM archive")
    parent = json.loads((root/"summary.json").read_text(encoding="utf8"))
    with np.load(root/"cell_register.npz", allow_pickle=False) as register:
        library, clones, counts, genes = (register[k] for k in ("library", "clone", "count", "gene"))
    checks = structural_checks()
    rows, decisions, diagnostics, clone_fold = [], [], {}, {}
    for held in wm.ROUTES:
        (out/held).mkdir(parents=True, exist_ok=True)
        for fold in range(5):
            name = f"{held}/fold_{fold}.npz"
            with np.load(root/name, allow_pickle=False) as f:
                levels, te, training = wm.inputs(f, held, fold, library, clones, counts)
                np.testing.assert_array_equal(genes[f["panel"][16:]], f["score_gene"])
                for c in clones[te]:
                    if clone_fold.setdefault(str(c), fold) != fold:
                        raise ValueError("An outer clone has more than one fold")
                base, beta, cost, curve, support = calibrate(f, training, wm)
                saved, error = score_predictions(f, held, fold, levels, te, library, clones,
                                                 base, beta, wm, rows, decisions)
                saved.update(held=held, fold=fold, test_source=te, clone=clones[te], prefix=library[te],
                             test_K=f["test_K"], levels=levels, models=np.array(MODELS), rank=RANK,
                             base=base, beta=beta, grid=GRID, grid_loss=curve, selected_loss=cost)
                diagnostics[name] = dict(beta=beta.tolist(), training_edges=support.tolist(),
                                         half_composition_max_abs=error,
                                         exact_K_wide_donors=int((saved["wide_donor"] >= 0).sum()))
            np.savez_compressed(out/name, **saved)
            print(f"{held} fold {fold} complete", flush=True)
    frame = pd.DataFrame(rows, columns=["held", "fold", "rotation", "context", "cut_i", "cut_j", "clone",
                                        "method", "metric", "value"])
    frame.to_csv(out/"unit_losses.csv.gz", index=False)
    pd.DataFrame(decisions, columns=["held", "fold", "rotation", "context", "source", "clone", "method",
                                     "utility", "actual_difference", "predicted_difference", "choose_left",
                                     "regret"]).to_csv(out/"decisions.csv.gz", index=False)
    scores, _ = wm.summarize(frame)
    replay = {"fixed_"+label: "kernel_"+old for label, old in BUDGETS.items()}
    replay.update({"direct_"+label: "affine_"+BUDGETS[label] for label in ("zero", "marker16", "wide")})
    replay.update(rawdirect_zero="rawdirect_0", rawdirect_marker16="rawdirect_16")
    for metric in ("cut", "endpoint", "change", "branch", "clone_by_branch"):
        for model, prior in replay.items():
            now, old = scores[metric][model], parent["scores"][metric][prior]
            np.testing.assert_allclose(now["value"], old["clone_rmse"], atol=1e-10, rtol=0)
            if (now["clones"], now["physical_rows"]) != (old["clones"], old["physical_rows"]):
                raise ValueError("Baseline support differs from the parent archive")
    np.testing.assert_allclose(scores["clone_by_branch"]["feedback_zero"]["value"],
                               scores["clone_by_branch"]["persist_zero"]["value"], atol=1e-12)
    report = dict(folds=5, held_routes=wm.ROUTES, source_sha256=hashes, combined_sha256=signature,
                  scoring_sha256=SCORER_SHA, script_sha256=wm.digest(Path(__file__)),
                  structural_checks=checks, verified_baseline_replays=5*len(replay),
                  model_axis_order=["model", "suffix", "axis"], models=MODELS, suffixes=wm.ACTIONS,
                  penalty=PENALTY, grid=GRID.tolist(), scores=scores, comparisons=comparisons(frame, wm),
                  diagnostics=diagnostics)
    (out/"summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wm-run", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rollout-code", type=Path, default=DEFAULT_SCORER)
    parser.add_argument("--self-check", action="store_true", help="Check propagation on fixed synthetic inputs")
    args = parser.parse_args()
    if args.self_check:
        print(json.dumps(structural_checks(), indent=2))
    elif args.wm_run is None or args.out is None:
        parser.error("--wm-run and --out are required for a data run")
    else:
        run(args.wm_run.resolve(), args.out.resolve(), args.rollout_code.resolve())
