# Query-level causal study, 2026-12-01

The starting point is the R5 distinction between a supported contrast in a specified linear model and an effect identified by the observation and assignment design. Each round below records the decision before examining its numerical result. The accompanying report records outcomes and subsequent decisions. All eight tests use unnamed numerical treatments, abstract outcomes, and prespecified potential-outcome laws. The frozen Cuomo file is used only to count actual data units.

## 1. Assignment and receipt

Construct a binary randomized assignment, two possible receipt states and three monotone compliance types with different baseline risks and treatment effects. Calculate the exact assignment contrast, as-treated contrast, instrumental-variable ratio and population receipt effect. A second model will change only never-observed potential outcomes. If the assignment law agrees across both models while the receipt effect changes, keep separate query labels for assignment, complier and population effects. A direct effect of assignment will challenge the exclusion restriction.

## 2. Adjustment under residual selection

Round 1 produced the same observed law at population receipt effects 0.198 and 0.323. Examine an alternative claim about observed receipt. Compare crude, pre-treatment-stratified and oracle contrasts with the population intervention effect in a four-stratum model. Turn the hidden factor's role in treatment selection off, then on. Retain an informative baseline placebo and an irrelevant baseline placebo to check which biases a null result can actually detect.

## 3. Bounded residual selection

In round 2, adjustment recovered 0.23979 with hidden selection, versus the true effect of 0.14, even though an unrelated placebo was exactly null. Freeze the observed joint law there. For a binary outcome compute sharp bounds as a function of a limit on the differences in mean potential outcomes between treatment groups within each measured stratum. Independently solve a linear program over the entire counterfactual response-type distribution. Record the first sensitivity value that permits a zero effect and the hidden sensitivity visible only to the simulator.

## 4. Rare or absent treatment in a target stratum

Round 3 required an externally justified selection limit to keep a sign. Now remove confounding by design, keep 40 independent units per stratum and vary the second stratum's assignment probability through 0.50, 0.10, 0.02 and 0.00. Use a two-stratum target mix with opposite signed effects. Compare exact inverse-probability precision with repeated draws, and evaluate the identification width without extrapolation when an arm is structurally absent. Compare trimming with the original target.

## 5. Dependence and interval coverage

Round 4 gave a 0.446 chance of seeing zero treated units in the rare stratum. Establish which units count toward a precision claim. Simulate 12 independent blocks with two wells each, randomize the two labels within each block, and increase cells per well from 4 to 32 and 128. Keep exactly the same point estimator for an independent-cell pooled interval and a paired-block interval. Compare 95% coverage and widths with known population effect 0.18. Use the released Cuomo derived panel to count actual cells, linked groups and dependency components, separately from this synthetic coverage test.

## 6. Transport to a different environment

Round 5 recovered near-95% coverage over independent simulated blocks, while Cuomo has just three held-out dependency components. A precise source effect need not transfer. Give the source both randomized arms and give the target its own covariates and control outcomes. Build two target worlds agreeing on all of those data. Test transport by reweighting under a constant conditional risk difference, relaxing that invariance, and measuring one target subgroup in a randomized arm. Record whether a low-weight and a high-weight subgroup can distinguish the two prespecified worlds, and how much interval width a perfect subgroup measurement would remove more generally.

## 7. Spatial assignment and graph error

In round 6, one target outcome measurement separated worlds only in the subgroup where their treated risks differed. Extend the same design question to assignments in a graph. Enumerate all 128 binary allocations on a seven-node ring under independent node assignment, treatment of exactly three nodes, and all-or-none allocation. With the outcomes fixed, compare exposure-probability weighting under the true graph and a connected degree-preserving graph with different edges. Examine separate own, untreated-neighbor and joint contrasts. Record design support for each contrast and any failure caused by the chosen graph.

## 8. A policy contrast when local exposure is uncertain

Round 7 produced a spill estimate of zero under independent assignment and −0.15 under fixed-count assignment with a degree-matched alternative graph, even though the real simulated spill was +0.30. Define an observable intervention on peer-assignment policy while keeping a randomly chosen focal node untreated. Independently assign each of six peers with probability 0.20 or 0.80. Compare the policy effect across the two candidate true graphs and contrast it with a specific edge toggle. For the same target and number of independent clusters, compare balanced direct randomization of policy with normalized importance weighting from a 0.50 assignment design. Compute variance by complete enumeration, with an independent readout error of SD 0.15.

After the initial eight results, the targeted literature audit located Weinstein and Nevo (2026), equation (5). Add their multiple-network exposure agreement estimator as a secondary comparator to round 7. Keep all graph assignments, outcomes and contrasts fixed. Check the joint inclusion probabilities and randomization standard deviation in addition to the expected spill contrast. This post hoc comparison expands the published-method benchmark in round 7.
