# How much of a third transition survives a fourth-order start?

[ustat_extension.py](../ustat_extension.py) computes a scalar RNA interval from four starting moments, known cell count, three fixed external rule tables and one four-knot readout. A separate oracle can see all initial cell probabilities. The interval concerns **one specified finite-bag model calculation**. Its width does not quantify future RNA variability, forecast error, treatment benefit or privacy. A later section derives a separate population approximation bound for any number of steps. That general bound is a proposal and is outside the three-edge executable.

## Independent review of the current U path

**Observation and roles.** [Frozen](../ustat_encode.py) sets the knots, prior and optional compact decoder on 2,048 PBMC training cells. The released encoder uses [per-cell attention across gene groups](../../../../src/world/encoder.py) and the [calibrated cell coordinates](../../../../src/world/model.py) before pooling. Its parent checkpoint has its own training and normalization history. The 64-axis RNA mode uses piecewise linear interpolation so the starting mean decodes exactly within its knot range. In this mode every axis evolves independently given the metadata. Two bags with the same per-gene empirical distributions and entirely different gene coexpression can be indistinguishable. The 16-axis encoder can mix genes before the same factorization. Its decoder can mix axes with signed weights. A scalar bound for a single axis cannot be copied to every decoded gene.

The [data constructor](../ustat_data.py) compares feature order, chained IDs, middle arrays, splits and action fields. The [role receipt](../evidence/ustat_roles.json) records 117 natural training paths in 98 groups, seven natural test groups and 198 B targets reused from A. B has two distinct training origins and only one test origin, shared across ten paths for five compounds. The B start is a matched vehicle reference. Pretreatment RNA is unobserved. The same exposure continues. On both two-edge archives, the recorded suffix determines the prefix. Natural paths have a single schedule. The [historical audit](release-path.md) adds the original physical-control and raw-index checks. Whole-array hashes alone would miss partially overlapping cell bags. Keep A and B roles aligned, avoid counting reused labels as independent evidence, and describe B uncertainty over compounds conditional on the single test reference. On [the external nuclei data](core-external.md), overlapping windows from one donor remain dependent. A complete three-edge path requires four observations from that donor. [Sanger](../DISTINCT.md) offers three selected clocks and two stimulated intervals. Its eligibility uses availability at later times, so its estimand concerns the eligible subset.

**Routing and budget.** The [rule generator](../ustat_model.py) has a common metadata stem and separate axis outputs. First logits see the first interval only. The shared terminal call uses the cut and current metadata. The [fit code](../ustat_fit.py) routes the plug-in inputs separately and actually resets the reset arm at A. The [blind forecast](../ustat_forecast.py) computes predictions ahead of observed restarts. The direct arm sees the full schedule, while the suffix arm sees only its second descriptor. Both share the auxiliary cut losses, output width, optimization budget and [contraction shapes](fast-contract.md) with the shared fit. Prefix weights in the shared stem always multiply zero inputs. The full-plan direct model can activate them. Shared and reset models also differ in their backward paths. Report measured timings and the same-suffix comparison. The [archived microbenchmark](../evidence/ustat_time.json) times only operators and their logits. The [numerical checks](../evidence/ustat_numerics.json) test equality to the full operator.

The quartic direct fit adds a larger head. The flex model also consumes the propagated root and is a hybrid control. A compiled direct head exactly reproduces a fixed two-step forecast. The metadata MLP producing a free table need not reproduce the same function across all schedules. The frozen-clock control retains event, active status and cell-line fields. The [ridge controls](../ustat_baselines.py) include a raw-origin route outside the compact representation. A comparison with that route measures both encoding and dynamics. It cannot isolate the latter.

**Boundary cases to check before interpreting failures.**

* The fast path in **Rule.forward** does not implement the zero-time and explicit relative-null bypass used in **Rule.step**. **World.rollout** does not take a relative-null mask. Compare active positive intervals only or handle identity intervals consistently and count actual transitions. The [preflight](../ustat_preflight.py) tests the step bypass separately.
* In **World.initial_state**, the plug-in mode replaces moments by powers at the origin. After two active edges, **World.step** still truncates the state. For a true empirical plug-in comparator evaluate $F_t$ directly on the previous normalized mean at **every** edge. The executable below does that for the same fixed weights.
* The B peer test permits differing fingerprints while holding the first nine metadata fields fixed. That is a mismatched action-history diagnostic. No distinct donor with the identical B schedule exists here. Adding a peer displacement can also produce a negative second moment despite a nonnegative first. Inspect both moments and marginal consistency before labeling a disrupted cut a probability state.
* The trained off-diagonal rows may equal the average of the diagonal rows. In this affine case the full population response contains no curvature. If all output rows coincide, no donor information remains. Near saturation of the knots, rare programs, an almost constant action response or a highly contractive final edge can all yield tiny interval widths. Check actual forecast skill and within-clock response variation against the [rank audit](rank-test.md), unary parent, mean, plug-in, matched direct and measured restart separately.

## Three estimands and one observation budget

Fix an axis and a bag of $n=10$ observed probabilities $x_i\in\Delta^3$. The separately trained rule at interval $s$ is

$$
F_s(p)=(1-\lambda)pA_s+\lambda\sum_{i,j}p_i p_j C_{s,ij},\qquad
A_{s,i}=C_{s,ii},\qquad C_{s,ij}=C_{s,ji}.
$$

Each row is a categorical distribution. The external descriptors select tables independently of the starting bag. Use $\lambda=1/4$ unless testing an explicitly different parent. Products of rules define a mixture of trees. Let $a_{t,r}$ be the probability of $r$ leaves, given by the coefficient of $z^r$ in $G_t$, where $G_0=z$ and $G_t=(1-\lambda)G_{t-1}+\lambda G_{t-1}^2$.

| Quantity | Definition and interpretation |
| --- | --- |
| Population response | $f_t(p)=F_t\circ\cdots\circ F_1(p)$ for the true mean cell feature $p$. This also equals the expectation of the full distinct-leaf calculation when there are enough conditionally iid starting cells and the encoding and rules are fixed independently. |
| Empirical plug-in V | $f_t(\bar x)$ starts from the measured mean and iterates the current predicted mean. It is exactly computable from $U_1$. The same observed index can occur several times. Its expectation can differ from the population response. |
| Finite distinct response | For each tree, average its output over ordered assignments of **distinct** starting cell indices to all leaves. The full average through edge three uses at most eight indices. It is a deterministic functional of this bag for $n\ge8$, including with dependent cells. |

The standard fourth-order update keeps the unnormalized contribution $R_{t,4}$ of trees with at most four leaves. Its mass is $w_t=\sum_{r\le4}a_{t,r}$. The reported root is $R_{t,4}/w_t$ when $w_t>0$. At the primary mixing weight, $1-w_3=0.02532958984375$. That scalar is common to all active schedules at this depth. It describes the omitted tree mass. It does not measure an observed response difference. For scalar knots $d$, its old worst-case error bound against the finite distinct response is $(1-w_3)\operatorname{range}(d)$. For the unnormalized output the omitted part lies between $(1-w_3)\min d$ and $(1-w_3)\max d$. Distinguish the two conventions.

## Extension using only the 35 input bins

Independently draw an auxiliary label $L_i$ with probabilities $x_i$ for each observed cell. This is an algebraic device. Randomly permute the labels. Their full counts $\beta$ sum to $n$. Let $z_\beta$ be the unknown count distribution. Conditional on these counts, drawing $r$ distinct labels gives probabilities

$$
E_{n,r}[\beta,\alpha]=\frac{\prod_{j=1}^4{\beta_j\choose\alpha_j}}{{n\choose r}},\qquad |\alpha|=r .
$$

The unordered histogram $q_r$ of the observed distinct tensor weights each representative entry by $r!/\prod_j\alpha_j!$. By construction $q_r=E_{n,r}^\top z$. The available $q_4$ has 35 entries. Lower orders follow by thinning. At $n=10$, $z$ has 286 entries. The feasible set is

$$
\mathcal Z=\{z\ge0:E_{n,4}^\top z=q_4\}.
$$

Normalization follows because all rows of $E$ sum to one. Each feasible vector defines an exchangeable law by drawing counts and uniformly permuting a multiset. Conversely every such law has this representation. The actual bag induces a particular $z$ via the coefficients of $\prod_i(\sum_j x_{ij}t_j)$. This factorization, and the requirement that each cell interpolate only neighboring knots, are extra restrictions. Thus the LP bounds are sharp for the exchangeable extension and outer bounds for the actual set of compatible soft bags. Constructing LP extremizers alone would not prove that corresponding cellwise bags exist.

**Compiling the tree values.** Write $T_{s,r}(\alpha)$ for the row of root probabilities, already multiplied by $a_{s,r}$, averaged over leaf-label orders conditional on counts $\alpha$. Initialize $T_{0,1}=I$. Each unary contribution is $(1-\lambda)T_{s-1,r}A_s$. For each ordered split $i+j=r$ and every $\alpha$, add

$$
\lambda\sum_{\gamma\le\alpha,\ |\gamma|=i}
 E_{r,i}[\alpha,\gamma]\,
 C_s\big(T_{s-1,i}(\gamma),T_{s-1,j}(\alpha-\gamma)\big)
$$

using the bilinear extension of $C_s$. This is conditioning on the labels routed to the first subtree. All terms are nonnegative. The code combines the two orders of unequal sizes by symmetry. The row sums at each degree must equal the corresponding tree mass.

At depth three, write $w=w_3$, $h=1-w$, $d$ for the four knots and

$$
L=\sum_{r=1}^4 E_{4,r}T_{3,r},\qquad
H=\sum_{r=5}^8 E_{n,r}T_{3,r},\qquad
s=q_4^\top Ld,\qquad c=Hd/h.
$$

For $h=0$ use $c=0$. The full finite-model scalar is $s+h z^\top c$. Solve two linear programs over $\mathcal Z$ to obtain $l=s+h\min_z z^\top c$ and $u=s+h\max_z z^\top c$. At $w>0$ the original normalized answer is $s/w$, and its maximum possible absolute discrepancy over the relaxation is

$$
B=\max(|s/w-l|,|s/w-u|)\le h\,\operatorname{range}(d).
$$

This follows by writing the difference as $h(z^\top c-s/w)$, where both terms in parentheses are mixtures of the same four knots. If the knots vary and all rule entries are strictly positive, the scalar mixtures lie strictly inside the knot range, giving a strict improvement for $0<h,w<1$. The size of this improvement is empirical. For pure binary rules $w=0$ at depth three, so the original normalized read is undefined. The full finite response still exists.

**Optimality and limits.** The scalar midpoint uniquely minimizes worst-case absolute or squared error over the interval, with worst absolute loss $(u-l)/2$. This is a minimax approximation to the finite model under an explicit relaxation. A midpoint can lie outside the family of soft-bag responses. It has no general unbiasedness, Bayes optimality or biological accuracy guarantee. For fixed rules the expected bias of the midpoint relative to the population model, under the iid conditions, is bounded in magnitude by the expectation of its half-width. The width of a particular observed bag cannot replace that expectation. Joint optimization of a difference between two schedules on the same bag can reuse **one** $z$ and the difference in objective vectors. Subtracting separate marginal intervals is weaker.

## Why some sparse bags are determined

* For hard labels, the total count of label $j$ has mean $n q_{1,j}$ and second factorial moment $n(n-1)q_{2,jj}$. The corresponding variance is zero for each label. Every feasible extension therefore uses the same deterministic counts. This can happen even if all 35 observed bins are positive.
* If an anchor label has at most three observed cells with any probability outside it, the total probability of four non-anchor draws is zero. Every feasible count vector then has at most three non-anchor labels, because a vector with four or more gives positive probability to that event. The probabilities of non-anchor count patterns are recovered from largest to smallest total by thinning. For any maximal pattern, observing all its non-anchor counts has positive coefficient and excludes smaller or incomparable patterns. Subtract its contribution and continue. This triangular argument also applies whenever feasible support is independently known to have at most four non-anchor labels. Four non-anchor cells alone need not establish that upper bound from $q_4$.
* Exact zero bins exclude every count vector capable of producing them. Linear independence of the surviving columns of $E_{n,4}^\top$ suffices for uniqueness. **unique_solution** records this sufficient test. A false value leaves uniqueness open, since nonnegativity can still remove solutions. A singleton output interval may also result from a constant objective even when many extensions are feasible.
* Small $n$ narrows the possible count grid at fixed $q_4$. At $n=4$ the thinning matrix is the identity but an eight-leaf distinct assignment is impossible. There is no general monotone relation between bag size and the observed interval width across different bags.

**An actual soft-bag collision.** Use only two adjacent programs. Give five cells probabilities $x_j=1/2+0.49\cos(2\pi j/5+\theta)$ for program one, and the complement for program zero. Give five additional cells probability 0.8. For phases $0$ and $\pi/5$, the sums of powers through order four agree, because all Fourier harmonics of orders one through four sum to zero around a regular pentagon. Their fifth powers differ. Newton's identities give identical $q_4$. With the limiting binary rule that returns one only on input $(1,1)$ and the tied identity unary rule, the response in the scalar coordinate is an iterate of $(1-\lambda)p+\lambda p^2$. At $0<\lambda<1$ it contains positive coefficients of degrees five through eight. The fifth elementary symmetric sum of the varying cells changes, while all lower ones agree. Multiplication by the five common factors preserves the direction of all higher differences. Consequently the two finite responses differ. This establishes failure of universal exact recovery even for neighboring-knot codes. The executable checks this case with finite logits close to the limiting rule.

## One precomputed scalar readout is globally minimax

For the fixed schedule, number of starting cells and scalar readout, write $E=E_{n,4}$ and $t=ELd+Hd$. The count-space target on an arbitrary exchangeable extension is $z^\top t$. An estimator observes only $q=E^\top z$. Define

$$
r_*=\min_{b\in\mathbb R^{35}}\|t-Eb\|_\infty.
$$

The variables are unconstrained signed coefficients. An affine intercept is already possible because $E\mathbf1=\mathbf1$. This is a discrete Chebyshev approximation of the elevated coefficients on the full count grid. It can be solved once with 35 coefficients and a scalar objective bounding 572 inequalities for $n=10$. Online evaluation is a dot product $q^\top b$. The coefficients may lie outside the knot range. Constraining every coefficient to be a probability or imposing one vector decoder changes the problem.

**Proposition.** Over all exchangeable extensions on $n$ labels,

$$
\min_{\phi}\ \sup_{z\in\Delta}\big|t^\top z-\phi(E^\top z)\big|
=r_*=\tfrac12\max_{q\in E^\top\Delta}(u(q)-l(q)).
$$

Here $\phi$ can be any scalar predictor. The interval endpoints refer to the actual LP optima, before floating-point safety margins.

**Proof.** For fixed $b$, taking $\phi(q)=b^\top q$ gives maximum absolute error $\|t-Eb\|_\infty$ because a point mass on a count vector realizes each coordinate. This proves the first upper bound. The finite LP dual of the discrete approximation problem is

$$
\max_v\ v^\top t\quad\text{subject to}\quad E^\top v=0,\quad\|v\|_1\le1 .
$$

To see it directly, use nonnegative multipliers for $t-Eb\le r\mathbf1$ and $Eb-t\le r\mathbf1$ and subtract them to form $v$. The constraints on the free coefficients give $E^\top v=0$, and the total multiplier budget is at most one. Conversely the positive and negative parts of every feasible $v$ give valid multipliers. The primal is feasible and bounded below, so strong duality applies.

Since $E\mathbf1=\mathbf1$, the positive and negative parts of $v$ have equal mass at most $1/2$. If $r_*>0$, scale an optimizer to unit $\ell_1$ norm. The distributions $z^+=2v_+$ and $z^-=2v_-$ have exactly the same observation and targets separated by $2r_*$. Any single output on that observation misses at least one target by $r_*$. Conversely half the difference of any two compatible extensions is dual feasible, proving that no fiber has a larger width. The case $r_*=0$ follows from exact linear recovery. This also proves that the conditional midpoint and the precomputed linear predictor share the same global worst-case loss. The midpoint minimizes each fiber's worst loss individually. If the linear predictor falls outside the conditional interval, projection onto that interval cannot increase error against any compatible target.

**Exactly which domain is covered?** Every count-space vertex is achievable by a hard program bag provided all four knot labels are possible. Therefore the same optimum holds among linear-in-$q$ estimators even over the class of such actual bags. The dual extremizers can require mixtures of many vertices. Such mixtures need not factor into independent categorical assignments from a fixed bag of soft cells. An unrestricted nonlinear estimator can exploit this extra structure. For instance hard bags alone are recoverable from the first moment by a nonlinear count decoder. No theorem here makes the linear estimator optimal over every nonlinear estimator on physical bags. The same distinction applies to a subset of biologically realistic RNA compositions.

**Stability and independent verification.** For a proposed primal solution, $U=\|t-Eb\|_\infty$ is an upper bound. A dual objective computed with nonzero equality residual requires correction. For a left-inverse candidate $J$ satisfying $\eta=\|I-JE\|_\infty<1$ in the induced matrix norm, any optimizer obeys

$$
\|b_*\|_\infty\le M=\frac{\|J\|_\infty(\|t\|_\infty+U)}{1-\eta}.
$$

Indeed $b_*=JEb_*+(I-JE)b_*$ and $\|Eb_*\|_\infty\le\|t\|_\infty+U$. For any nonzero numerical vector $v$, including one with a small stationarity residual,

$$
\frac{(|v^\top t|-M\|E^\top v\|_1)_+}{\|v\|_1}\le r_*\le U.
$$

This follows by adding and subtracting $v^\top Eb_*$. To improve numerical conditioning remove the known $ELd$ contribution first, center the remaining target by a constant, and rescale it to order one. Transform both solutions and bounds back. Save margins, the reconstructed compatible pair when available, and an independent residual recomputation. A near-null vector alone does not produce an exactly indistinguishable pair.

## Population model bias at greater depth

The finite calculation ends where a tree needs more distinct observed cells than the bag contains. At $t=4$ a ten-cell input cannot support all sixteen-leaf terms. Restricting the model to a hard binary subfamily gives a necessary condition for unbiasedness. The expectation of any statistic of $n$ independent Bernoulli observations is a polynomial of degree at most $n$ in their success probability. An iterated affine-plus-square map has degree $2^t$ for every positive binary mixture with a genuine quadratic term in that subfamily. Exact unbiasedness cannot hold uniformly if $n<2^t$. Even at $n=10,t=3$, a linear function of $q_4$ has expectation of degree at most four. The soft-bag collision above separately rules out universal recovery of the finite-bag oracle. A nonlinear readout, an estimated transition and repeated normalization require their own analyses.

The following alternatives control the **bias of the current estimator** for the infinite-population model under conditionally iid sampling and externally fixed tables. Write $Q_s(p)=E[\widehat R_{s,4}/w_s]$. Because $w_s$ is determined by the fixed mixture, $Q_s$ is a degree-at-most-four polynomial. Compute its coefficient table by keeping only degrees one through four in the positive recurrence for $T_{s,r}$, degree-elevating to four and dividing by $w_s$. In this recurrence the absence of zero-input branches ensures that a discarded term never reappears. These operations do not require another RNA measurement.

1. **Use the final table.** Let $\delta(C_s)$ denote the maximum total variation distance between any two rows across the ordered input pairs. Unary rows are a subset. Both the retained and omitted root laws are convex mixtures of these rows. Their separation is at most $\delta(C_s)$. Therefore
   $$
   {\rm TV}(f_s(p),Q_s(p))\le(1-w_s)\delta(C_s).
   $$
   For one gene, replace the previous omitted-mass times knot range bound by $(1-w_s)\operatorname{range}_{ij}(C_{s,ij}d)$. With strictly positive tables and nonconstant knots the latter is strictly smaller whenever the mass loss is positive. These two bounds also apply to the finite distinct calculation while all trees fit.
2. **Propagate a local approximation error.** Form $D_s(p)=F_s(Q_{s-1}(p))-Q_s(p)$ with $Q_0(p)=p$. Whatever the depth, this polynomial has degree at most eight. Use the same coefficient multiplication formula with a four-plus-four split to obtain 165 rows and elevate the lower-degree terms. If the resulting coefficient vectors are $d_\alpha$, set $\epsilon_s=\max_\alpha\|d_\alpha\|_1/2$. The Bernstein weights are nonnegative and sum to one, so the true local total variation error is at most $\epsilon_s$. For a stochastic matrix let $\delta$ denote its row diameter in total variation. A valid Lipschitz factor is
   $$
   L_s=(1-\lambda)\delta(A_s)+2\lambda\max_j\delta(C_{s,\cdot j}).
   $$
   Expand the symmetric bilinear difference using $(p-q)$ and $(p+q)$ and apply the stochastic contraction bound to each fixed second input. Starting at $e_0=0$, the recursion
   $$
   e_s=\min\{(1-w_s)\delta(C_s),\,L_s e_{s-1}+\epsilon_s\}
   $$
   bounds the population root bias uniformly over $p$. The first two local defects vanish in exact arithmetic. The second term can exploit cancellation between neighboring approximations. Report which term controls the certificate. The calculation is linear in depth and in the 64 axes. For a compact decoder, an absolute bound per RNA gene is the sum over axes of the corresponding root bounds times the ranges of that gene's four decoder coefficients on each axis. The constant bias cancels.
3. **Keep the finite and population questions separate.** A finite extension through $r\le n$ can still bound its omitted fifth-through-$n$th contributions using $q_4$. The further mass $\sum_{r>n}a_{s,r}$ pertains to an unobserved model term. It cannot supply a full distinct finite answer. Each normalized result requires positive retained mass. When the rules are exogenous, the full empirical plug-in is available at arbitrary depth from the original mean. Its realized difference from the truncated forecast is computable directly and mixes the estimand change with truncation.

A complementary approximation can remove a common nonnegative component from a rule. For example, take $g_k=\min_{ij}C_{ij,k}$ and subtract $g$ from both unary and binary rows. The population polynomial is unchanged after adding the constant vector $g$ once. Tracking degrees zero through four in the **original input polynomial** now preserves all discarded-degree logic under addition and multiplication. Lower orders can gain mass through the constant component. Recompute a bound using the new tail and the coefficient difference from the old normalized predictor. This is an alternative approximation, since the retained trees and normalization change. A naive four-slot propagation with constant branches can lose intermediate terms that later depend on at most four original cells. Keep the coefficient calculation separate from the existing state implementation.

## Bernstein degree reduction and what changing the grid means

For a fixed degree-eight population response, let $t^{(m)}$ be its Bernstein coefficients on the four-category simplex at any degree $m\ge8$. Conditioning on counts shows that elevating degree $r$ to $m$ is exactly multiplication by $E_{m,r}$. This is also obtained by multiplying by $(\sum p_j)^{m-r}=1$ and grouping coefficients. In particular $t^{(n)}=t$ for the actual three-edge calculation above. For every fixed $b$ and every conditionally iid population,

$$
|\mathbb E[q_4^\top b]-f_3(p)d|\le\|t^{(m)}-E_{m,4}b\|_\infty .
$$

The right side controls bias. It does not control sampling error of a realized $q_4$. The best coefficient error $r_m$ is nonincreasing with $m$ because simultaneous elevation from $m$ to $m+1$ is a stochastic row average. It converges to the best continuous uniform approximation error by quartics. To see this, the Bernstein convex hull property gives the continuous error as a lower bound. Fix one continuous minimizer. For its residual polynomial $g$ of degree at most eight, each degree-$m$ coefficient is an average of the degree-eight coefficients under sampling without replacement from that count vector. The value $g(\beta/m)$ is the corresponding average with replacement. The absolute difference is bounded by the range of degree-eight coefficients times $1-(m)_8/m^8$ by coupling on no repeated index. That term vanishes uniformly. Evaluating the fixed minimizer gives the matching upper limit.

For $m=n$, the coefficient error has the stronger interpretation of the worst finite-bag error of the linear readout. Choosing a larger **virtual** degree can tighten a population bias bound but changes the count-extension feasible set. An observed ten-cell marginal may have no extension to a larger bag. Using the virtual grid as a finite-bag certificate would be invalid. The degree-eight local-defect calculation is attractive at long horizons because it avoids a degree-$2^t$ global expansion.

## Implementation, verification and deployment limits

Use **prepare(logits, knots, n=10, pair=.25)** once per axis and external schedule. It accepts three $10\times4$ tables of finite logits, a four-vector of RNA readout values and $n$ in 8, 9 or 10. Reuse the plan only for the same ordered rules and knots. For the 64-gene identity code each axis has its own rules and four knots. Pass double-precision count bins in the order of sorted four-tuples used by [the full implementation](../ustat_state.py). Do not pass a single ordered tensor entry without multiplicity.

| Function | Information and result |
| --- | --- |
| **interval(q4, plan, witness=False)** | Reads 35 normalized bins and the fixed plan. Returns bounds, midpoint, normalized truncated read, empirical plug-in, retained and omitted masses, remaining support size and solver diagnostics. With witnesses, includes sparse primal count probabilities and globally repaired dual vectors for each signed tail objective. |
| **oracle(p, plan)** | Reads all $n$ starting cell probability rows. Computes the count distribution by forward categorical convolution and returns its fourth marginal and exact-model root and readout. This path uses privileged input detail for checking a compressed calculation. |
| **evaluate(p, logits, knots, pair=.25, witness=False)** | Convenience harness calling both. Real experiments should also independently form $q_4$ from the saved initial distinct moments, compare the two bin vectors, and compare the reported truncated read against three unnormalized full updates followed by one normalization. |
| **check()** | Uses a separate subset recursion over actual cell indices to verify the full and retained terms. Tests dense, hard, sparse, pure unary and pure binary cases, both primal and dual witnesses, the empirical plug-in and the pentagon collision. |

**Numerical status.** In exact arithmetic a lower dual vector $y$ satisfies $Ey\le c$, so $q^\top y$ is a lower bound. Solve with $-c$ to bound the opposite side. The implementation reconstructs prices for rows removed by exact zeros, subtracts the largest positive dual violation plus a scale-dependent guard from each price, then recomputes the inequalities. The constant correction uses $E\mathbf1=\mathbf1$. It also intersects with the trivial cost range on allowed rows. It reports the maximum marginal residual of both sparse nonnegative primal candidates and the larger absolute primal-to-dual difference in RNA units. The latter is a numerical diagnostic when equality is only approximate.

Use float64 throughout the reconstruction. The stored float32 training tensor can lose small bins. Even a tiny positive bin cannot safely be snapped to zero. A reported replay on Cuomo found a positive bin near $2.29\times10^{-11}$ associated with a spurious infeasibility under presolve. The current [solver call](../ustat_extension.py) disables presolve and requests $10^{-10}$ feasibility tolerances. The [SciPy 1.10.1 HiGHS dual simplex manual](https://docs.scipy.org/doc/scipy-1.10.1/reference/optimize.linprog-highs-ds.html) documents the equality marginals and numerical tolerances. Solver tolerances can still exceed some bin masses. Check actual residuals, objective differences and coverage against the independently evaluated response. The observed floating-point guards do not constitute an outward-rounded formal proof. If a known bound $\|q-q^\star\|_1\le\epsilon$ applies to two normalized inputs, any globally feasible dual for a **full** objective gives a conservative lower estimate $q^\top y-\epsilon(\max y-\min y)/2$. Include the known low-order part in that dual. Support pruning based only on rounded zeros and intersecting with its restricted cost range can invalidate this robust bound. The present executable assumes exact-bin semantics with numerical diagnostics. A certified implementation for uncertain inputs would need explicit bin intervals and verified arithmetic for the table transformations and LP witnesses.

**Use and falsification.** With 64 independent RNA axes, an unpruned per-query envelope can require 128 small LPs. The global linear solution amortizes work over queries sharing an exact schedule. Report both compilation and online cost, storage, rates of unresolved LPs, numerical residuals, forecast accuracy at every observed time, and the distribution of widths and errors per independent donor. Use the same frozen logits, start, intervals and scalar readout for the comparison of normalized fourth-order truncation, exact empirical plug-in, full finite calculation and the compressed predictor. Compare with unary and constant response controls. Repeated subsamples of a single donor assess sampling sensitivity. They do not increase the number of independent donors.

A perfect approximation of the specified rule can still be a poor biological forecast. A model that mostly predicts its training mean can produce a tiny width. A deployment argument would require a real constraint on what can be retained, measurable cost or accuracy benefits and representative independent validation. At ten cells, 35 bins per gene can actually occupy more space than ten original RNA scalars. The moments may reveal exact counts in sparse cases and provide no privacy guarantee. If the ten cellwise probabilities can legitimately be kept, computing the full three-step answer may be cheaper and more accurate than solving two LPs per axis. The scalar global readout is schedule-specific and cannot by itself replace a reusable latent state. Neither the LP, a narrow interval nor a held trajectory supplies unmeasured alternative suffix outcomes, identifies a causal pathway or establishes an individual decision rule.

## What the archived runs establish

The [three-edge protocol](../DEPTH.md) is a retrospective approximation test. It uses three already trained natural RNA models and does not refit on either extension. The [source receipt](../evidence/depth_input.json) gives 40 paths from 36 Cuomo donors at intervals of 24, 24 and 24 hours and three complete GSE305370 donors at 24, 24 and 72 hours. The 7,680 and 576 scalar comparisons include seeds and genes. They count numerical checks. Biological replication is limited to the independent sources.

| Quantity | Cuomo | GSE305370 |
| --- | ---: | ---: |
| Maximum absolute discrepancy between the stored 35 bins and oracle thinning | $5.55\times10^{-16}$ | $2.22\times10^{-16}$ |
| Largest primal marginal residual | $6.46\times10^{-11}$ | $4.66\times10^{-13}$ |
| Largest absolute primal-to-dual difference in RNA units | $1.66\times10^{-11}$ | $3.13\times10^{-10}$ |
| Mean original omitted-mass bound | 0.23330 | 0.23330 |
| Mean refined bound on the original truncated prediction | 0.0038024 | 0.0042300 |
| Mean interval width | $3.25\times10^{-7}$ | $3.20\times10^{-7}$ |
| Mean absolute midpoint difference from the finite calculation | $8.90\times10^{-8}$ | $2.99\times10^{-8}$ |
| Maximum absolute difference between deployed float32 and reconstructed truncated read | $1.06\times10^{-6}$ | $5.58\times10^{-7}$ |
| Measured endpoint RNA RMSE with all finite terms | 0.69294 | 0.97948 |
| Measured endpoint RNA RMSE with origin persistence | 0.37493 | 0.44277 |

The [independent scoring pass](../depth_bound.py) found [zero misses of the reconstructed finite response](../evidence/depth_verification.json) at the registered $10^{-8}$ tolerance. This tolerance exceeds the median reported widths. The float32 discrepancies also exceed many widths. Do not claim that a float32 deployment has been verified to lie inside an exact real interval. The [synthetic check](../evidence/uext_checks.json) distinguishes the hard and sparse cases from the equal-moment collision. The latter has a finite response difference of $7.60\times10^{-7}$ inside a wider relaxation interval of $3.83\times10^{-5}$. The [initial solver failure](../evidence/depth_first_failure.json) is retained. The [replay receipt](../evidence/depth_reproduction.json) identifies the executable and artifacts included in that run.

The [global compiler](../depth_compile.py) removes a least-squares component and optimizes the rescaled residual. The [fixture](../evidence/depth_compiler_fixture.json) checks its dual pair. Across 192 fixed functions per study, [the global compiler results](../evidence/depth_compiler.json) have mean worst-case bounds of $7.22\times10^{-5}$ and $7.97\times10^{-5}$, respectively, against least-squares bounds of $1.49\times10^{-4}$ and $1.64\times10^{-4}$. On the observed queries, the mean absolute discrepancies from the finite model were **smaller for least squares** than for the global minimax fit in both studies. The conditional midpoint was more accurate again. This is consistent with their different objectives. The original truncated read even has slightly lower measured endpoint RMSE than the full finite calculation. The principal empirical failure is already present at the first observed interval, where no tree mass is missing. Restoring higher orders alone does not resolve it.

## Prior work and scope of the contribution

* [Carlier, Friesecke and Vögler, Probability Theory and Related Fields 2023](https://portal.fis.tum.de/en/publications/convex-geometry-of-finite-exchangeable-laws-and-de-finetti-style-/), [Theorems 4.2 and 5.1](https://arxiv.org/pdf/2106.09101#page=24), characterize finitely representable marginals and their extremal mixtures. Our four-category hypergeometric matrix specializes that representation. [Prékopa, Discrete Applied Mathematics 1990](https://www.sciencedirect.com/science/article/pii/0166218X9090068N) formulates finite-support moment bounds as linear programs.
* [Sukharev, Journal of Complexity 1986](https://www.sciencedirect.com/science/article/pii/0885064X86900099) proves existence of an optimal affine method for a linear quantity on a convex class with linear observations. [Foucart, Journal of Complexity 2026](https://doi.org/10.1016/j.jco.2025.101981), [§2.1 and appendix](https://foucart.github.io/publi/OR_Multivalued_v_final.pdf#page=5), revisits the scalar statement and gives a modern treatment of vector prediction. [Wu and Yang, Appendix E](https://arxiv.org/pdf/1407.0381#page=27) give the moment-matching duality behind twice the best uniform approximation error. Their interval formulation has a finite count-grid counterpart here.
* [Lee and Park, 1997](https://doi.org/10.1017/S0004972700031312), formulate Bézier degree reduction via elevation matrices and compare discrete and continuous squared distances. [Arslan and Tiemessen, IEEE Transactions on Robotics 2022](https://doi.org/10.1109/TRO.2022.3187296), [Definition 6, Propositions 2 and 11](https://arxiv.org/pdf/2201.07834#page=6), use maximum control-point distance and its behavior under elevation. [Titi and Garloff, Applied Mathematics and Computation 2017, Eq. 8 and following range enclosure](https://www-home.htwg-konstanz.de/~garloff/AMC17.pdf#page=3), give a multivariate simplex formulation. [Nacu and Peres, Eqs. 7–9](https://arxiv.org/pdf/math/0309222#page=7) explicitly relate coefficient compatibility at two degrees to hypergeometric sampling in a binary simulation problem.

These are close precedents for the core mathematics. The project-specific contribution is the combination of the action-conditioned tree coefficients, the exact finite-bag reference, the restriction to the already stored fourth marginal and a check of whether the resulting approximation error explains a biological forecast failure. This review makes no priority claim for optimal recovery, moment LPs, degree reduction or their underlying duality. It provides no evidence of causal identification.
