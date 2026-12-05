"""Finite-state research prototype. All probabilities concern synthetic categorical states."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np


def project(joint, base, affinity):
    """Freeze a mode kernel by matching each origin's reference mode and destination margins."""
    C, K = joint.shape
    if base.shape != (K, K) or affinity.shape != (C, K, K):
        raise ValueError("joint [mode,state], base [state,state], affinity [mode,state,state]")
    if (not all(np.isfinite(a).all() for a in (joint, base, affinity))
            or (joint < 0).any() or (base < 0).any() or (affinity <= 0).any()
            or not np.isclose(joint.sum(), 1) or not np.allclose(base.sum(1), 1)):
        raise ValueError("probability inputs and strictly positive affinities required")
    kernel = np.broadcast_to(base, (C, K, K)).copy()
    for i in range(K):
        positive_modes = joint[:, i] > 0
        if not positive_modes.any():
            continue
        positive_dest = base[i] > 0
        modes = np.flatnonzero(positive_modes)
        dest = np.flatnonzero(positive_dest)
        row = joint[modes, i] / joint[:, i].sum()
        col = base[i, dest]
        f = affinity[:, i, :][np.ix_(modes, dest)].copy()
        for _ in range(10000):
            f *= (row / f.sum(axis=1))[:, None]
            f *= col / f.sum(axis=0)
            if np.max(np.abs(f.sum(axis=1) / row - 1)) < 1e-13:
                break
        else:
            raise ArithmeticError("matrix scaling failed")
        kernel[modes[:, None], i, dest] = f / row[:, None]
    return kernel


def step(joint, kernel):
    return np.einsum("ci,cij->cj", joint, kernel)


def condition(joint, likelihood):
    if not np.isfinite(likelihood).all() or (likelihood < 0).any():
        raise ValueError("invalid likelihood")
    mass = joint * likelihood
    if mass.sum() <= 0:
        raise ValueError("zero probability observation")
    return mass / mass.sum()


def smooth(joint, kernels, end_likelihood):
    likelihood = end_likelihood
    for kernel in reversed(kernels):
        likelihood = np.einsum("cij,cj->ci", kernel, likelihood)
    return condition(joint, likelihood)


# Each synthetic action requests a fixed equilibrium rate toward class 1,
# a relaxation speed per hour, and a preference of mode 0 for class 1.
ACTIONS = {"prime": (.5, .16, .21), "B": (.57, .12, 9.), "C": (.50, .09, .10)}


def action(name, hours):
    if not np.isfinite(hours) or hours < 0:
        raise ValueError("invalid duration")
    p, rate, odds = ACTIONS[name]
    move = -np.expm1(-hours * rate)
    base = (1 - move) * np.eye(2) + move * np.array([[1-p, p], [1-p, p]])
    affinity = np.repeat(np.array([[[1., odds]], [[1., 1/odds]]]), 2, axis=1)
    return base, affinity


def freeze(joint, schedule):
    prior = joint.copy()
    marginals = [prior.sum(0)]
    kernels = []
    base_error = []
    for name, hours in schedule:
        base, affinity = action(name, hours)
        kernel = project(prior, base, affinity)
        prior = step(prior, kernel)
        marginals.append(marginals[-1] @ base)
        base_error.append(float(np.max(abs(prior.sum(0) - marginals[-1]))))
        kernels.append(kernel)
    return kernels, marginals, base_error


def run():
    prior = np.array([[.30, .20], [.30, .20]])
    schedules = {a:[("prime", 24.), (a, 48.)] for a in ("B", "C")}
    paths = {a:freeze(prior, s) for a,s in schedules.items()}
    first = paths["B"][0][0]
    mid = step(prior, first)
    # A separate same-clone sister and the focal cell are conditionally iid given U.
    mode_y = mid / mid.sum(1, keepdims=True)
    likelihood = mode_y[:, [1]]
    generic = np.full_like(likelihood, float(mid.sum(0)[1]))
    methods = {"no_observation":mid, "own_sister_1":condition(mid, likelihood),
               "own_sister_0":condition(mid, 1-likelihood),
               "independent_other_clone":condition(mid, generic)}
    values = {name:{a:float(step(m, paths[a][0][1]).sum(0)[1]) for a in schedules}
              for name,m in methods.items()}
    winners = {k:max(v, key=v.get) for k,v in values.items()}
    assert winners["no_observation"] == "B" and winners["own_sister_1"] == "C"
    assert winners["own_sister_0"] == winners["independent_other_clone"] == "B"
    assert np.allclose(methods["no_observation"], methods["independent_other_clone"])
    # Direct same-information comparator: enumerate the focal trajectory and
    # the separate observed sister's trajectory, sharing only their clone mode.
    direct_values = {s:{} for s in (0,1)}
    for s,a in product((0,1),schedules):
        result = np.zeros(2)
        for c,i,h,j in product(range(2), repeat=4):
            sister = prior[c,h] / prior[c].sum() * first[c,h,s]
            result += prior[c,i] * first[c,i,j] * sister * paths[a][0][1][c,j]
        direct_values[s][a] = float(result[1]/result.sum())
    direct_error = max(abs(direct_values[s][a]-values[f"own_sister_{s}"][a])
                       for s,a in product((0,1),schedules))
    assert direct_error < 1e-12
    probabilities = mid.sum(0)
    own = sum(probabilities[s]*max(direct_values[s].values()) for s in (0,1))
    # Draw a foreign sister independently and misleadingly treat its label as this clone's.
    wrong = sum(probabilities[s]*values["no_observation"][winners[f"own_sister_{s}"]] for s in (0,1))
    skip = max(values["no_observation"].values())
    assert own > skip > wrong
    sequential = condition(condition(mid, likelihood), 1-likelihood)
    pooled = condition(mid, likelihood * (1-likelihood))
    observed_mean = sum(mid.sum(0)[s] * methods[f"own_sister_{s}"] for s in (0, 1))
    assert np.allclose(sequential, pooled) and np.allclose(observed_mean, mid)
    pair = {"prime24_B48":paths["B"][1][-1], "B48_prime24":freeze(prior, list(reversed(schedules["B"])))[1][-1]}
    assert not np.allclose(*pair.values())
    end_likelihood = np.tile([.12, .86], (2, 1))
    smooth_start = smooth(prior, paths["B"][0], end_likelihood)
    direct = np.zeros_like(prior)
    for c,i,j,k in product(range(2),repeat=4):
        direct[c,i] += prior[c,i] * first[c,i,j] * paths["B"][0][1][c,j,k] * end_likelihood[c,k]
    direct /= direct.sum()
    err = float(np.max(abs(smooth_start-direct)))
    assert err < 1e-12 and not np.allclose(smooth_start, prior)
    collapsed = np.tile(np.array([[0.,1.], [0.,1.]])[None], (2,1,1))
    collapsed_error = float(np.max(abs(smooth(prior,[collapsed],end_likelihood)-prior)))
    assert collapsed_error < 1e-12
    max_error = max(v for route in paths.values() for v in route[2])
    identity_error = float(abs(step(prior,freeze(prior,[("prime",0.)])[0][0])-prior).max())
    assert max_error < 1e-12 and identity_error < 1e-12
    return {"scope":"synthetic known-law positive control; no efficacy outcome or training data",
            "max_unobserved_marginal_error":max_error,"zero_hours_error":identity_error,
            "action_utilities_class1":values,"winners":winners,
            "expected_utility_over_all_observations":{"own_sister":float(own),"skip":float(skip),
                "misattributed_foreign_sister":float(wrong)},
            "same_information_direct_enumeration_max_error":direct_error,
            "sister_1_likelihood_by_mode":likelihood[:,0].tolist(),
            "matched_exposure_order_terminal_marginals":{k:v.tolist() for k,v in pair.items()},
            "pooled_sequential_max_error":float(abs(sequential-pooled).max()),
            "posterior_average_prior_max_error":float(abs(observed_mean-mid).max()),
            "backward_smoothing":smooth_start.tolist(),"backward_enumeration_max_error":err,
            "collapsed_endpoint_no_identification_max_error":collapsed_error}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n", encoding="utf-8")
