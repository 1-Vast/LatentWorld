"""Eight query-level causal checks with known potential-outcome laws."""

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import scipy
from scipy import optimize, stats


HERE = Path(__file__).resolve().parent
R5 = HERE.parents[1] / "causal_queries"


def round1():
    # Entries describe never-takers, compliers, and always-takers.
    mass = np.array([0.30, 0.50, 0.20])
    baseline = np.array([0.15, 0.38, 0.65])
    effect = np.array([0.10, 0.32, 0.04])
    receipt = np.array([[0, 0, 1], [0, 1, 1]])

    def observed_law(base, tau, direct=0.0):
        probability = np.zeros((2, 2, 2))
        for z in (0, 1):
            chance = base + receipt[z] * tau + direct * z
            for d in (0, 1):
                group = receipt[z] == d
                probability[z, d, 1] = 0.5 * mass[group] @ chance[group]
                probability[z, d, 0] = 0.5 * mass[group] @ (1.0 - chance[group])
        return probability

    def summaries(law):
        by_z = law.sum(axis=(1, 2))
        by_d = law.sum(axis=(0, 2))
        assignment = np.diff(law[:, :, 1].sum(axis=1) / by_z).item()
        first_stage = np.diff(law[:, 1, :].sum(axis=1) / by_z).item()
        as_treated = np.diff(law[:, :, 1].sum(axis=0) / by_d).item()
        return dict(assignment=assignment, first_stage=first_stage,
                    wald=assignment / first_stage, as_treated=as_treated)

    law = observed_law(baseline, effect)
    other_baseline = np.array([0.15, 0.38, 0.55])
    other_effect = np.array([0.45, 0.32, 0.14])
    other = observed_law(other_baseline, other_effect)
    np.testing.assert_allclose(law, other, atol=1e-15)
    result = summaries(law)
    np.testing.assert_allclose(result["wald"], effect[1])
    assert not np.isclose(mass @ effect, mass @ other_effect)
    violated = summaries(observed_law(baseline, effect, direct=0.06))
    np.testing.assert_allclose(violated["wald"] - effect[1], 0.06 / result["first_stage"])
    return dict(**result, complier_effect=effect[1], population_effect=mass @ effect,
                other_population_effect=mass @ other_effect,
                max_observed_probability_difference=np.max(np.abs(law - other)),
                direct_assignment_increment=0.06, violated_exclusion=violated)


def selection_model(hidden_selection):
    x, u = np.indices((2, 2))
    probability = 0.10 + 0.32 * x + hidden_selection * u
    y0 = 0.10 + 0.18 * x + 0.22 * u
    y1 = y0 + 0.16 - 0.08 * x + 0.04 * u
    return probability, y0, y1


def conditional_mean(value, weight):
    return np.sum(value * weight, axis=1) / weight.sum(axis=1)


def round2():
    result = {}
    for name, selection in (("measured_only", 0.0), ("hidden_selection", 0.36)):
        probability, y0, y1 = selection_model(selection)
        observed1 = conditional_mean(y1, probability)
        observed0 = conditional_mean(y0, 1.0 - probability)
        crude = np.average(y1, weights=probability) - np.average(y0, weights=1.0 - probability)
        _, u = np.indices(probability.shape)
        placebos = {}
        for label, risk in (("linked_to_hidden", 0.2 + 0.5 * u), ("unrelated", np.full((2, 2), 0.5))):
            placebos[label] = (conditional_mean(risk, probability) -
                               conditional_mean(risk, 1.0 - probability)).mean()
        oracle = (probability * y1 / probability -
                  (1.0 - probability) * y0 / (1.0 - probability)).mean()
        result[name] = dict(crude=crude, adjusted_x=(observed1 - observed0).mean(),
                            oracle_x_u=oracle, true_ate=(y1 - y0).mean(),
                            conditional_probability_range=[probability.min(), probability.max()],
                            adjusted_placebo_contrasts=placebos)
    np.testing.assert_allclose(result["measured_only"]["adjusted_x"], result["measured_only"]["true_ate"])
    assert result["hidden_selection"]["adjusted_x"] > result["hidden_selection"]["true_ate"]
    np.testing.assert_allclose(result["hidden_selection"]["adjusted_placebo_contrasts"]["unrelated"], 0)
    return result


def selection_bounds(e, m0, m1, limit):
    # Missing risks for Y(1) among controls and Y(0) among the treated.
    known = e * m1 - (1.0 - e) * m0
    low = known + (1.0 - e) * np.maximum(0, m1 - limit) - e * np.minimum(1, m0 + limit)
    high = known + (1.0 - e) * np.minimum(1, m1 + limit) - e * np.maximum(0, m0 - limit)
    return np.array([low.mean(), high.mean()])


def response_type_bounds(e, m0, m1, limit):
    a, y0, y1 = np.array(list(itertools.product((0, 1), repeat=3))).T
    observed = np.where(a == 1, y1, y0)
    margins = np.array([(a == level) & (observed == y) for level, y in
                        itertools.product((0, 1), repeat=2)], dtype=float)
    observed_mass = [(1-e)*(1-m0), (1-e)*m0, e*(1-m1), e*m1]
    selection_weight = a / e - (1-a) / (1-e)
    selection = np.stack([selection_weight * y0, selection_weight * y1])
    result = []
    for sign in (1., -1.):
        solved = optimize.linprog(sign * (y1 - y0), A_eq=margins, b_eq=observed_mass,
                                  A_ub=np.vstack([selection, -selection]),
                                  b_ub=[limit] * 4, bounds=(0, None), method="highs")
        assert solved.success, solved.message
        result.append(sign * solved.fun)
    return result


def round3():
    probability, y0, y1 = selection_model(0.36)
    e = probability.mean(axis=1)
    m1 = conditional_mean(y1, probability)
    m0 = conditional_mean(y0, 1 - probability)
    true_gap = max(np.abs(m1 - conditional_mean(y1, 1-probability)).max(),
                   np.abs(conditional_mean(y0, probability) - m0).max())
    estimates = {}
    residuals = []
    for limit in (0., 0.05, 0.10, 0.15, 0.25, 1.):
        analytic = selection_bounds(e, m0, m1, limit)
        independent = np.mean([response_type_bounds(p, a, b, limit) for p, a, b in
                               zip(e, m0, m1)], axis=0)
        residuals.append(np.max(np.abs(analytic - independent)))
        np.testing.assert_allclose(analytic, independent, atol=1e-12)
        estimates[f"{limit:.2f}"] = analytic.tolist()
    truth = (y1 - y0).mean()
    at_gap = selection_bounds(e, m0, m1, true_gap)
    assert at_gap[0] <= truth <= at_gap[1]
    tipping = optimize.brentq(lambda s: selection_bounds(e, m0, m1, s)[0], 0., 1.)
    return dict(bounds=estimates, zero_enters_at=tipping, actual_max_hidden_mean_gap=true_gap,
                truth=truth, bound_at_actual_gap=at_gap.tolist(),
                largest_disagreement_with_response_type_lp=max(residuals))


def round4():
    weights = np.array([0.35, 0.65])
    m0, m1 = np.array([0.25, 0.55]), np.array([0.45, 0.25])
    tau = m1 - m0
    n, repetitions, seed = 40, 10000, 826104
    rng = np.random.default_rng(seed)
    regimes = {}
    for rare in (0.50, 0.10, 0.02):
        e = np.array([0.5, rare])
        var = m1/e + m0/(1-e) - tau**2
        centered_var = m1*(1-m1)/e + m0*(1-m0)/(1-e)
        estimates = np.zeros(repetitions)
        for x in (0, 1):
            p = e[x]
            masses = [(1-p)*(1-m0[x]), (1-p)*m0[x], p*(1-m1[x]), p*m1[x]]
            counts = rng.multinomial(n, masses, size=repetitions)
            estimates += weights[x] * (counts[:, 3]/p - counts[:, 1]/(1-p)) / n
        regimes[f"{rare:.2f}"] = dict(
            empty_treated_probability=(1-rare)**n,
            empty_treated_frequency=np.mean((counts[:, 2] + counts[:, 3]) == 0),
            ipw_exact_sd=np.sqrt(weights**2 @ var/n),
            oracle_centered_exact_sd=np.sqrt(weights**2 @ centered_var/n),
            ipw_empirical_sd=estimates.std(ddof=1), ipw_empirical_mean=estimates.mean(),
        )
    interval = [weights[0]*tau[0] - weights[1]*m0[1],
                weights[0]*tau[0] + weights[1]*(1-m0[1])]
    np.testing.assert_allclose(interval[1] - interval[0], weights[1])
    assert tau[0] > 0 > weights @ tau
    return dict(target_ate=weights @ tau, trimmed_ate=tau[0], target_mass_trimmed=weights[1],
                units_per_stratum=n, replicates=repetitions, seed=seed, regimes=regimes,
                structurally_absent_target_interval=interval)


def panel_units():
    path = R5 / "cuomo_means.npz"
    with np.load(path, allow_pickle=False) as data:
        split_counts = {}
        for label in np.unique(data["split"]):
            use = data["split"] == label
            split_counts[label] = dict(group_pairs=int(use.sum()),
                                       dependency_components=len(np.unique(data["unit"][use])),
                                       distinct_experiments=len(np.unique(data["experiment"][use])))
        return dict(derived_panel="research/v5/causal_queries/cuomo_means.npz",
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    groups=int(data["cells"].shape[0]), cells_by_day=data["cells"].sum(axis=0).tolist(),
                    split_counts=split_counts, array_fields=sorted(data.files))


def round5():
    blocks, repetitions, seed, tau = 12, 6000, 826105, 0.18
    block_sd, well_sd, cell_sd = 0.4, 0.35, 0.7
    rng = np.random.default_rng(seed)
    blocks_mean = rng.normal(scale=block_sd, size=(repetitions, blocks, 1))
    wells = rng.normal(scale=well_sd, size=(repetitions, blocks, 2))
    treated_second = rng.random((repetitions, blocks, 1)) < 0.5
    assigned = np.where(treated_second, wells, wells[:, :, ::-1]) + blocks_mean
    assigned[:, :, 1] += tau
    regimes = {}
    for cells in (4, 32, 128):
        means = assigned + rng.normal(scale=cell_sd / np.sqrt(cells), size=assigned.shape)
        within_ss = cell_sd**2 * rng.chisquare(cells-1, size=means.shape)
        by_arm = means.mean(axis=1)
        differences = means[:, :, 1] - means[:, :, 0]
        estimate = differences.mean(axis=1)
        np.testing.assert_allclose(estimate, by_arm[:, 1] - by_arm[:, 0], atol=1e-14)
        pooled_ss = (within_ss + cells*(means - by_arm[:, None, :])**2).sum(axis=(1, 2))
        arm_size = blocks * cells
        iid_se = np.sqrt(2 * pooled_ss / ((2*arm_size - 2) * arm_size))
        block_se = differences.std(axis=1, ddof=1) / np.sqrt(blocks)
        iid_half = stats.t.ppf(0.975, 2*arm_size-2) * iid_se
        block_half = stats.t.ppf(0.975, blocks-1) * block_se
        err = np.abs(estimate - tau)
        regimes[str(cells)] = dict(
            mean_estimate=estimate.mean(), exact_sampling_sd=np.sqrt(2*(well_sd**2+cell_sd**2/cells)/blocks),
            empirical_sampling_sd=estimate.std(ddof=1),
            cell_iid_coverage=np.mean(err <= iid_half), paired_block_coverage=np.mean(err <= block_half),
            mean_cell_interval_width=2*iid_half.mean(), mean_block_interval_width=2*block_half.mean(),
        )
    return dict(blocks=blocks, wells_per_block=2, repeats=repetitions, seed=seed, true_effect=tau,
                block_sd=block_sd, well_sd=well_sd, cell_sd=cell_sd, by_cells_per_well=regimes,
                published_cuomo_panel_inventory=panel_units())


def round6():
    source = np.array([0.8, 0.2])
    target = np.array([0.25, 0.75])
    source_control = np.array([0.15, 0.45])
    source_treated = np.array([0.50, 0.35])
    target_control = np.array([0.25, 0.55])
    effect = source_treated - source_control
    worlds = {
        "invariant": target_control + effect,
        "shifted": target_control + effect + np.array([0.0, -0.24]),
    }
    # Observed binary risk laws include both source arms and only target controls.
    available = np.concatenate([source, source_control, source_treated, target, target_control])
    result = {}
    for label, treated in worlds.items():
        assert ((0 <= treated) & (treated <= 1)).all()
        anchor = {}
        for x in (0, 1):
            unknown = 1-x
            center = target[x] * (treated[x]-target_control[x])
            anchor[str(x)] = [center - target[unknown]*target_control[unknown],
                              center + target[unknown]*(1-target_control[unknown])]
        result[label] = dict(target_effect=target @ (treated - target_control),
                             target_treated_risks=treated.tolist(),
                             observed_law=available.tolist(), interval_one_anchored_stratum=anchor)
    np.testing.assert_allclose(result["invariant"]["observed_law"], result["shifted"]["observed_law"])
    def transport_bounds(delta):
        low = np.maximum(-target_control, effect - np.asarray(delta))
        high = np.minimum(1-target_control, effect + np.asarray(delta))
        return [target @ low, target @ high]
    return dict(
        naive_source_effect=source @ effect, standardized_source_effect=target @ effect, worlds=result,
        no_transport_restriction=transport_bounds([1., 1.]),
        shift_limit_point_one_each=transport_bounds([0.10, 0.10]),
        shift_limit_zero_point_two_four=transport_bounds([0., 0.24]),
        anchor_risk_difference_between_worlds=(worlds["shifted"] - worlds["invariant"]).tolist(),
    )


def graph_outcomes(assignments, step):
    n = assignments.shape[1]
    nodes = np.arange(n) - (n-1)/2
    count = np.roll(assignments, step, axis=1) + np.roll(assignments, -step, axis=1)
    g = count/2
    baseline = 0.18 + 0.02*nodes
    direct = 0.20 + 0.01*nodes
    spill = 0.30 + 0.015*nodes
    outcome = baseline + direct*assignments + spill*g + 0.08*assignments*g
    return count, outcome


def mapped_estimands(assignments, probabilities, count, outcome):
    estimates = {}
    inclusion = {}
    for a, k in itertools.product(range(2), range(3)):
        selected = (assignments == a) & (count == k)
        p = probabilities @ selected
        inclusion[f"{a},{k}"] = np.min(p)
        if np.all(p > 0):
            estimates[a, k] = (selected * outcome / p).mean(axis=1)
    def contrast(high, low):
        if high in estimates and low in estimates:
            return (estimates[high] - estimates[low]) @ probabilities
        return None
    spill_sd = None
    if (0, 0) in estimates and (0, 2) in estimates:
        spill_by_assignment = estimates[0, 2] - estimates[0, 0]
        spill_sd = np.sqrt((spill_by_assignment - spill_by_assignment @ probabilities)**2 @ probabilities)
    return dict(min_inclusion_by_own_and_treated_neighbor_count=inclusion,
                direct_no_treated_neighbors=contrast((1, 0), (0, 0)),
                spill_both_neighbors_treated_focal_untreated=contrast((0, 2), (0, 0)),
                spill_randomization_sd_one_cluster=spill_sd,
                joint=contrast((1, 2), (0, 0)))


def round7():
    n = 7
    assignments = np.array(list(itertools.product(range(2), repeat=n)))
    true_count, outcome = graph_outcomes(assignments, 1)
    alternate_count, alternate_outcomes = graph_outcomes(assignments, 2)
    # An undefined count does not contribute to any common exposure class.
    agreement_count = np.where(true_count == alternate_count, true_count, -1)
    treated_count = assignments.sum(axis=1)
    designs = dict(independent=np.ones(len(assignments)), fixed_three=treated_count == 3,
                   all_or_none=(treated_count == 0) | (treated_count == n))
    result = {}
    for label, support in designs.items():
        law = support / np.sum(support)
        result[label] = dict(
            patterns=int(np.count_nonzero(law)), true_graph=mapped_estimands(assignments, law, true_count, outcome),
            alternative_graph=mapped_estimands(assignments, law, alternate_count, outcome),
            simultaneous_graph_agreement=mapped_estimands(assignments, law, agreement_count, outcome),
            agreement_with_other_graph_true=mapped_estimands(assignments, law, agreement_count, alternate_outcomes))
    spill = "spill_both_neighbors_treated_focal_untreated"
    np.testing.assert_allclose(result["independent"]["true_graph"][spill], 0.30)
    np.testing.assert_allclose(result["independent"]["alternative_graph"][spill], 0., atol=1e-14)
    np.testing.assert_allclose(result["independent"]["simultaneous_graph_agreement"][spill], 0.30)
    np.testing.assert_allclose(result["independent"]["agreement_with_other_graph_true"][spill], 0.30)
    assert result["fixed_three"]["simultaneous_graph_agreement"][spill] is None
    assert result["all_or_none"]["true_graph"][spill] is None
    return result


def round8():
    n, clusters, noise_sd = 7, 48, 0.15
    peers = np.array(list(itertools.product(range(2), repeat=n-1)))
    counts = peers.sum(axis=1)
    low, high, reference = [p**counts * (1-p)**(n-1-counts) for p in (0.2, 0.8, 0.5)]
    results = {}
    for label, step in (("step_one_true", 1), ("step_two_true", 2)):
        focal_outcomes = []
        for focal in range(n):
            assignments = np.insert(peers, focal, 0, axis=1)
            _, outcomes = graph_outcomes(assignments, step)
            focal_outcomes.append(outcomes[:, focal])
        y = np.array(focal_outcomes)
        m_low, m_high = (np.mean(y @ law) for law in (low, high))
        var_low = np.mean((y - m_low)**2 @ low) + noise_sd**2
        var_high = np.mean((y - m_high)**2 @ high) + noise_sd**2
        direct_variance = 2*(var_low + var_high)
        w_low, w_high = low/reference, high/reference
        influence = w_high*(y - m_high) - w_low*(y - m_low)
        variance_given_pattern = (w_high - w_low)**2 * noise_sd**2
        replay_variance = np.mean((influence**2 + variance_given_pattern) @ reference)
        intervention = np.zeros((2, n), dtype=int)
        intervention[1, 1] = 1
        _, edge_outcomes = graph_outcomes(intervention, step)
        edge_effect = edge_outcomes[1, 0] - edge_outcomes[0, 0]
        results[label] = dict(
            low_policy_mean=m_low, high_policy_mean=m_high, policy_difference=m_high-m_low,
            node_1_to_0_single_toggle=edge_effect, direct_design_sd=np.sqrt(direct_variance/clusters),
            replay_asymptotic_sd=np.sqrt(replay_variance/clusters),
            replay_to_direct_variance=replay_variance/direct_variance,
            relative_effective_sample_size_high=1/(reference @ w_high**2),
        )
    np.testing.assert_allclose(results["step_one_true"]["policy_difference"], 0.18)
    np.testing.assert_allclose(results["step_two_true"]["policy_difference"], 0.18)
    assert results["step_one_true"]["node_1_to_0_single_toggle"] > 0
    assert results["step_two_true"]["node_1_to_0_single_toggle"] == 0
    return dict(focal_nodes=n, peer_assignments_per_focal=len(peers), independent_clusters=clusters,
                peer_probabilities=[0.2, 0.8], reference_probability=0.5,
                measurement_noise_sd=noise_sd, worlds=results)


ROUNDS = [round1, round2, round3, round4, round5, round6, round7, round8]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", type=int, choices=range(1, len(ROUNDS) + 1),
                        default=len(ROUNDS), help="execute the specified prefix")
    parser.add_argument("--output", type=Path, help="write the JSON receipt here")
    args = parser.parse_args()
    receipt = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                   script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    receipt["rounds"] = {str(i): run() for i, run in enumerate(ROUNDS[:args.through], 1)}
    text = json.dumps(receipt, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.write_bytes(text.encode("utf-8"))
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
