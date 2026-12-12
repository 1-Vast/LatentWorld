# What a shared transition can identify

12 December 2026 · Mathematical audit for EM12 · No new data or scores

**Decision.** A predicted intermediate state can save computation or improve a finite-sample estimator. A claim of extra decision information requires an additional observation. The strongest defensible target here is a state that preserves the effect of choosing among supported continuations, transfers to held contexts, and can be challenged by new linked observations. Individual counterfactual reconstruction demands extra assumptions even after randomization.

## 1. Fix the information set before comparing models

Fix a prefix regime, decision time and target population. Let $X$ include the available history, clocks, matched background controls, admissible menu, all permitted training and reference observations, and frozen weights. Let $M$ be a real additional measurement available before suffix assignment $A$. Write $Y_a$ for utility under continuation $a$, on a common scale with larger values preferred. For information $F$, define

$$
V(F)=\mathbb E\left[\max_a \mathbb E(Y_a\mid F)\right].
$$

A blind predicted cut $S=f(X)$ satisfies $\sigma(X,S)=\sigma(X)$, hence $V(X,S)=V(X)$ and $V(S)\le V(X)$. A simulation seed independent of potential outcomes given $X$ has the same zero incremental value. A policy using $S$ can always be composed with $f$ to obtain an $X$-policy. This proof permits rich nonlinear rollouts and posterior samples. If the transition receives measured reference responses missing from the direct comparator, the information sets differ. A fair direct comparator gets the same references, matched intermediate training labels and tuning budget.

With two continuations put $\Delta=\mathbb E[Y_1-Y_0\mid X,M]$ and $\delta=\mathbb E[\Delta\mid X]$. For risk-neutral choice,

$$
V(X,M)-V(X)=\tfrac12\mathbb E\left[|\Delta|-|\delta|\right].
$$

This follows from $2\max(u,v)=u+v+|u-v|$ and the tower rule. The gain is positive exactly when a positive-mass set of $X$ has both strictly positive and strictly negative $\Delta$ with positive conditional probability. Ties alone give no benefit. For finite menus the zero-gain condition is existence of a common maximizing action across almost all measurements at almost every $X$. A perfect forecast of an additive shift common to all actions can reduce squared error arbitrarily while leaving value unchanged. This is an established conditional qualitative treatment effect criterion. See [Shi, Song and Lu, Annals of Statistics 2019](https://doi.org/10.1214/18-AOS1750), [§2.2, Definition 2.1, Eqs. 2.3–2.4 and Theorem 2.2](https://eprints.lse.ac.uk/102109/1/CQTEaccept.pdf#page=7). The identity above only needs integrable utilities and a finite menu. Turning observational regressions into potential-outcome means needs separate assumptions.

## 2. Three indistinguishable pairs of worlds

These examples use one prefix stratum unless indicated. They isolate three different missing links.

| Evidence available | Two data-generating laws agreeing on it | Consequence and smallest useful distinction |
|---|---|---|
| All constant paths and their measured cuts | Two actions $a,b\in\{-1,1\}$ at consecutive times, $M=a$, $Y=1/2+\lambda(a-b)/4$, with $\lambda=1$ or $-1$. All constant paths have $Y=1/2$. | The preferred order of the two switched paths reverses. One switched observation separates these noiseless examples. General order claims require both orders with comparable start and exposure. |
| Every fixed suffix has a known marginal law, and the cut distribution is known separately | $M$ is a fair bit. In one world $Y_a=\mathbf1\{a=M\}$. In the other $Y_a=\mathbf1\{a\ne M\}$. Each fixed suffix gives a fair outcome in both worlds. | Optimal adaptive rules are opposite. A linked $(M,A,Y)$ table under randomized assignment separates them. If all fixed-route means are known, their static ranking is already identified up to ties. |
| Even the complete randomized factual law of $(X,M,A,Y)$ | $U$ is an independent fair bit. One world has $Y_0=Y_1=U$, the other $Y_0=U,\ Y_1=1-U$. Every observable arm-conditional law agrees. | The probability that switching changes a unit's outcome is zero or one. No extra sample from this same randomized design resolves the coupling. Both worlds have identical pre-choice policy values. |

For binary outcomes with arm probabilities $p_a$, the proportion benefiting satisfies
$\max(0,p_1-p_0)\le P(Y_1=1,Y_0=0)\le\min(p_1,1-p_0)$.
This is a different question from adaptive value. See [Tian and Pearl, Annals of Mathematics and Artificial Intelligence 2000, Theorem 1, Eq. 29](https://ftp.cs.ucla.edu/pub/stat_ser/R271-A.pdf#page=16) under exogeneity.

### A sharp bound when only cut and arm marginals survive

At fixed $X=x$, suppose a binary cut has prevalence $q$, both binary utility marginals $p_a$ refer to this same population, and linkage is absent. Define

$$
t_a=P(M=1,Y_a=1\mid x),\quad
L_a=\max(0,p_a+q-1),\quad U_a=\min(q,p_a).
$$

Every pair $t_a\in[L_a,U_a]$ is feasible simultaneously. Construct each arm conditional on $M=1$ with success rate $t_a/q$ and on $M=0$ with rate $(p_a-t_a)/(1-q)$, taking potential outcomes conditionally independent for this construction. Omit null strata. Conversely the four nonnegative table entries force these limits.

Write $D=t_1-t_0$, $d=p_1-p_0$. The two cut strata contribute signed advantages $D$ and $d-D$ before division by their probabilities. Thus the conditional value gain is

$$
g(D)=\frac{|D|+|d-D|-|d|}{2},\qquad
0\ \le\ g(D)\ \le\ \max\{g(L_1-U_0),g(U_1-L_0)\}.
$$

Independence of $M$ gives $D=qd$ and attains zero. Convexity gives the upper endpoint rule, and the construction attains either endpoint. For $p_0=p_1=q=1/2$ the sharp range is $[0,1/2]$, even with infinitely many unlinked observations. Partial linkage can narrow the feasible interval. Average the conditional limits over the target population when strata have no cross-stratum restrictions. Include sampling uncertainty in the marginal probabilities before using an upper bound to rule out a costly measurement. Dichotomizing RNA or utility changes the estimand. This binary calculation cannot certify the value of a full continuous assay.

## 3. Identify a predictive equivalence class

Let $E,T_a,R$ be an encoder, updates and readout. Any admissible invertible $g$ gives $gE,\ gT_ag^{-1},\ Rg^{-1}$ with identical predictions at every depth. Transform initial states and measurement updates in the same coordinates. In a constrained model the admissible transformations are those preserving the model family. With disjoint domains and free domain-specific encoders and decoders, separate changes of coordinates may survive unless shared operators or linked anchors constrain them. An observed gene name fixes a readout axis. If the linear readout $B$ is known, states differing by a vector in its null space are still indistinguishable at that readout.

A testable alternative uses histories $h$ and a declared family of controlled tests. Equate two histories when every supported suffix, with its times fixed, induces the same **joint** distribution of future observations and utilities. This borrows the test perspective of [Littman, Sutton and Singh, NeurIPS 2001, Eqs. 1–3 and Theorem 1](https://papers.neurips.cc/paper_files/paper/2001/file/1e4d36177d71bbb3558e43af9577d70e-Paper.pdf#page=7). Their linear dimension bound concerns finite partially observable Markov models. For a recursive state, include tests closed under prepending an action and observation. Equal joint laws then give equal conditional predictions after any common positive-probability observation by division. For continuous measurements use conditional laws almost everywhere. Finite terminal means alone cannot establish this closure.

A narrower equivalence preserves expected utility **contrasts** over a fixed menu. With linear transitions and readout, stack the rows $B(T_s-T_{s_0})$ for supported suffixes $s$ against a reference $s_0$. Their common null space gives invisible directions for this contrast problem. With a calibrated common origin, equal rows across suffixes destroy all state dependence of the contrast. For the sole task of making a binary choice, even equal contrast magnitudes are unnecessary.

**A falsification by state collision.** Freeze the complete decision input, including any skip connection and contextual variables. Suppose two strata assigned an identical input have target masses $w_+,w_->0$ and opposite true conditional advantages of magnitude at least $\gamma>0$. Every decision depending only on that input loses at least $\gamma\min(w_+,w_-)$ against the two-stratum oracle. A policy selecting action one with probability $r$ loses at least $\gamma[w_+(1-r)+w_-r]$. This rules out decision sufficiency even with a perfect downstream head. For nearby continuous states a closeness claim requires a declared regularity bound. An $L$-Lipschitz **contrast** head cannot fit both signs with absolute error below $\gamma-L\|z_+-z_-\|/2$ on both strata. Without that restriction a near collision proves little. Use simultaneous uncertainty bounds on observed margins and fix strata without evaluation outcomes.

## 4. Which observations could identify the target?

For a fixed prefix, consistency, a well-defined assignment unit, absence of cross-unit interference, positive suffix probabilities and $A\perp(Y_0,Y_1)\mid X,M$ give
$\mathbb E[Y_a\mid X,M]=\mathbb E[Y\mid X,M,A=a]$.
The cut must precede assignment or be unaffected by it. Comparing policies that also change the prefix requires sequential exchangeability and coverage at earlier decisions and integration over each policy's induced histories. Conditioning on the realized cut alone does not recover a changed prefix. See [Murphy, JRSS B 2003, §2 and Eq. 2](https://academic.oup.com/jrsssb/article/65/2/331/7092852). Treat measurement as passive only if it leaves subsequent utility unchanged except for a separately accounted cost. A destructive assay can instead be a proxy from a matched sibling. Its value depends on that sampling design.

| Local evidence | Defensible target and boundary |
|---|---|
| [EM12 paired studies and 51-gene readout](../PROTOCOL_G.md) | Paired support can identify study-specific conditional prediction targets on its support. The 51 labels test transfer to disjoint output axes using a support-fitted reader. Native training elsewhere may include these genes. Gene labels do not specify a latent intervention, and decoded RNA requires a separately justified utility. |
| [LARRY experiment 3](../../../multistep-intervention/predictive-branches/SURVEY.md) and [barcode analysis](../../../multistep-intervention/2026-12-11-rna-barcode-state/REPORT.md) | D2 precedes the split. D4 was measured after arm-specific exposure. D6 sisters share ancestry and differ as sampled populations. A barcode links groups. Exchangeable splitting, comparable ascertainment and shared-parent blocking are needed to interpret differences as conditional clone-level responses. Restricting to dual survivors changes the population. |
| [CHLA-9 and A673](../evidence/lineage-menu.md) and [sequential assay](../../2026-12-12-mass-transition/FUNCTIONAL.md) | Sister utilities allow empirical policies to be compared on observed menus. Six and four lineages with shared parents and one separate assay background with 216 clock-dependent decisions give very few independent contexts. Screen outcomes supply no subsequent branch RNA. A clock-indexed mean cut can simply encode an already known clock. |
| [Popov](../evidence/popov-cut.md), [EKAR](../evidence/ekar-cut.md) and [spheroid menus](../evidence/spheroid-plan.md) | Fixed leg roles with systemic exposure support observed role contrasts. EKAR wells have one factual suffix and three acquisition days. A shared forecast cannot supply missing well outcomes. Spheroid switched routes test extrapolation from constant paths on the observed menus. None of these protocols by itself establishes randomized assignment conditional on the cut. |
| [MIX-Seq](../evidence/mix-plan.md) | Reference-assisted one-step action transfer can test an interaction with background. The four measured reference responses per action belong in the direct input. This design lacks a second decision. |

## 5. A certificate for additional measured decision value

Before evaluation, lock a rule $\pi(X,M)$, a finite class $\mathcal B$ of $K$ origin-only rules, and normalized utility $0\le Y\le1$ using external bounds. Use held independent units with known randomized assignment probabilities $e_a(X,M)\ge\epsilon>0$. For each baseline $b$, form

$$
\widehat d_b=\frac1n\sum_i
\frac{[\mathbf1\{A_i=\pi(X_i,M_i)\}-\mathbf1\{A_i=b(X_i)\}]Y_i}
{e_{A_i}(X_i,M_i)} .
$$

Conditional expectation over assignment gives the policy value difference. Each summand lies in $[-1/\epsilon,1/\epsilon]$. By [Hoeffding, JASA 1963, Theorem 2](https://www.tandfonline.com/doi/abs/10.1080/01621459.1963.10500830) and a union bound, a simultaneous one-sided lower bound at confidence $1-\alpha$ for the locked rule's gain over the best baseline is

$$
L=\min_{b\in\mathcal B}\widehat d_b-
\epsilon^{-1}\sqrt{2\log(K/\alpha)/n}.
$$

If $X$ is genuinely finite and the class covers **all** rules on its support, $L>c$ certifies positive oracle incremental value after constant cost $c$. Otherwise it certifies a gain over named policies only. Coarsening continuous $X$ changes that guarantee. A nonpositive bound can reflect low power. Average within independent clusters first for a cluster-weighted estimand and use their number for $n$. Overlapping refits and repeated splits do not constitute an independent locked-policy test. With complete observed sister menus use the paired utility difference directly, replacing the range factor $1/\epsilon$ by one. The target then concerns the sister assay unless comparability with the desired population is separately established.

## 6. What recent identification results actually require

These are targeted primary-source checks of archival publications. The statements below concern the indicated results. No benchmark was replicated.

| Publication and locator | Assumptions, guarantee and implication |
|---|---|
| [Yao et al., ICLR 2025, Unifying Causal Representation Learning, Assumption 2.1, Constraints 3.1–3.2, Theorem 3.1](https://proceedings.iclr.cc/paper_files/paper/2025/file/85381f4549b5ddf1d48e2e287d7d3d15-Paper-Conference.pdf#page=6) | Known groups of at least two views share each specified nontrivial invariance. Smooth encoders and selectors must preserve sufficient information and the invariances under their generative model. Recovery is up to within-block changes of coordinates. A similar empirical distribution across studies establishes no such pairing. |
| [Varıcı et al., JMLR 26, 2025, Score-based Causal Representation Learning, Theorems 5 and 25](https://jmlr.org/papers/volume26/24-0194/24-0194.pdf#page=31) | For their general smooth mixing model, observational data plus two hard intervention environments per latent node with known same-target pairing and the specified discrepancy condition suffice to recover the graph and coordinates up to relabeling and componentwise diffeomorphisms. Pairing concerns intervention targets. Paired donors and gene labels alone supply none of these target guarantees. |
| [Gao et al., Nature Communications 16, 6775, 2025, CausCell, Figs. 1 and 4b](https://www.nature.com/articles/s41467-025-62008-1#Fig4) | The publisher's indexed methods and figure passages describe a concept graph and an ablation removing the structural layer. Compare a proposed graph against independent concepts with the same labels. A sample-quality improvement can coexist with either unobserved individual coupling in §2. |
| [Wu et al., NeurIPS 2025 main conference, Learning Counterfactual Outcomes Under Rank Preservation](https://papers.nips.cc/paper_files/paper/2025/hash/d9e3587500916105767f0d4e05a29a09-Abstract-Conference.html), [author PDF, Assumption 4.2 and Proposition 4.3](https://haoxuanli-pku.github.io/papers/NeurIPS%2025%20-%20Learning%20Counterfactual%20Outcomes%20Under%20Rank%20Preservation.pdf#page=5) | With adjustment, overlap and perfect conditional rank concordance between scalar potential outcomes, the factual outcome's quantile identifies the other potential outcome in the continuous case. Randomization supplies no cross-world rank agreement. A factual terminal quantile is also unavailable before choice. |
| [Weinstein and Blei, JMLR 27, 2026, Hierarchical Causal Models, Theorems 12–13 and Appendix K.2](https://jmlr.org/papers/volume27/25-0899/25-0899.pdf#page=31) | With no hidden subunit confounding and unit-level treatment, failure to identify the intervention law of all observed endogenous variables in the model with the inner plate erased persists under hierarchy. The theorem concerns that joint target. Particular outcomes need separate analysis. Sampling more cells per well adds precision without supplying more independent assignments. |
| [Feng et al., ICLR 2026, Ada-Diffuser, §3.2, Assumptions 1–3 and Theorem 1](https://proceedings.iclr.cc/paper_files/paper/2026/file/e84aaafaf35a7e2b4389dfa22b0889c4-Paper-Conference.pdf#page=5) | First-order latent contextual dynamics, injective conditional operators and spectral uniqueness yield an identifiable latent posterior up to an invertible map. The theorem conditions on observations from $t-2$ through $t+1$. A blind cut at $t$ lacks that final observation. |
| [Nelson et al., ICLR 2026, Statistical and Structural Identifiability in Representation Learning, Definition 2 and informal Theorem 3](https://proceedings.iclr.cc/paper_files/paper/2026/file/f67e5f99b23b108a3a6665f410034bcd-Paper-Conference.pdf#page=6) | Independent non-Gaussian sources, smooth near-isometric invertible mixing and limiting perfect reconstruction with their model restrictions give approximate rigid ambiguity, further reducible by whitening and independent component analysis under conditioning requirements. Similarity across seeds cannot establish those structural assumptions for a lossy 65-to-8 projection. |

## 7. Falsifiable next decision

1. **Reject action shortcuts first.** Hold out whole physical groups and measured prefix-by-suffix combinations. Use a common test menu and matching time coverage. Fit action and clock means, an additive history-plus-action model, a direct interaction model and a direct model with the same measured cut where applicable. Subtract each history's action contrast from another history's contrast. A nonzero reproducible double difference rejects additive shortcuts. Direct interactions can also generate it. If clock determines action perfectly, action dependence remains unidentified there.
2. **Challenge the state itself.** Save one state before revealing the chosen suffix. Reload in reversed order, erase history, swap states within matched timing and assignment strata, refit without memory, and withhold one supported suffix combination across entire parent groups. Report signed margins, regret and uncertainty for each. An invariant score under state exchange weakens the attribution to individualized memory. An order-invariant implementation alone establishes software consistency.
3. **Separate measurement from transition.** Test the matched blind predictors on equal inputs. Separately estimate measured-cut value with the locked comparison in §5. If label linkage is absent, use the §2 interval for eligible binary targets. Treat gain after real measurement as evidence for the measurement. Only a further advantage over a direct model receiving that measurement supports the transition estimator. Stop short of transport claims outside tested contexts.

Prior work here already covers [squared conditional gains and small cut sensitivities](../../2026-12-11-conditional-cut-value/REPORT.md), [projected observation updates](../../2026-12-10-future-calibrated-update/THEORY.md), [shared quadratic heads and a nesting direct control](../../2026-12-11-held-query-allocation/SHARED_HEAD_PROTOCOL.md), [marginal-preserving couplings](../../../multistep-intervention/2026-12-05-marginal-joint-value/DERIVATION.md) and [opposite order extrapolations](../../../second-action-decisions/2026-12-04-second-core/drug/ecology/ORDER-CALIBRATION.md). The [companion review](frontier-worlds.md) proposes a direct residualized choice model. The additional research question is whether linked, independently evaluated data can narrow the decision-value interval, reject state collisions and certify a gain over a declared policy class. The algebra supplies checks on that claim. It establishes no priority claim or empirical success.
