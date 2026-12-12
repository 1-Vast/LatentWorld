# Can one scalar response survive several observed contexts?

12 December 2026. This is an exploratory mathematical audit of overlapping, nonclinical assay summaries. It uses no fitted parameters, model selections or strict-panel outcome values. It asks two different questions.

1. How sharply must **any** monotone response coordinate vary with the visible state to keep one value per paired unit?
2. How much discrepancy is unavoidable if a deterministic predictor cannot tell which second context is being requested?

Both are computable before fitting. A low obstruction permits an explanation. It does not establish that an estimator learned that explanation.

## Measurements and roles

Follow the [original design](../FUNCTION.md), [paired columns](../evidence/assay-design.md), [workbook provenance](../evidence/functional-intake.md) and [registry](../assay_registry.py). Use only the exact intersection of the two published cDNA labels after uppercasing and removing whitespace. Read only year, row, identity role and connected block from the registry archive. Scan the designated identifier columns of both workbooks, check that the 2024 entry is development and its 2026 match is in the identity-overlap role in the same block, then decode numerical fields for matched rows only. Average exact within-year repeats as in the registry. Protein aliases and shared positions alone do not qualify.

Each unit has two reference observations and two different pretreated contexts, one of each per year. Let $y,p,h$ be the authors' function, mature-protein proxy and post-challenge function, all in percentage points. Set

$$
z=\operatorname{asinh}((y,p)/20),\qquad d=(h-y)/20 .
$$

The four slots are reference 2024, second context 2024, reference 2026, second context 2026. The archive counts repeated reference means, with and without reported errors. Equal values may reflect reused summaries, rounding or replication. They do not establish independent repeated measurements. The comparisons are between reported units. They supply neither a within-cell temporal series nor evidence about clinical response.

## What is testable

In the [existing model](../response_transport.py), one seed represents a response by

$$
R(z,d)=e^{-\ell(z)}[d-m(z)],\qquad |\ell(z)|\le1.2.
$$

The pair of measurements requires $R(z_0,d_0)=R(z_1,d_1)$ for exact fit. If every observed $z$ is unique, a smooth unrestricted location field can simply interpolate $m(z_i)=d_i$ with disjoint smooth bumps and set all responses to zero. Smoothness without a numerical bound cannot rule this out. A fixed eight-unit network has further capacity restrictions.

Two different probes measured under the same two *exact* contexts identify an affine edge through the two observed pairs when their input increments differ. More paired probes in those contexts test that line. If different units occupy different visible contexts, pooling them as if they shared a common chart within a year changes the model. The following bound avoids that pooling.

### Feasibility theorem

Fix $a=e^{-1.2}$ and $b=e^{1.2}$. Enlarge the inverse fields to continuous functions $R$ with two restrictions on the observed increment range.

- At each $z$, all secant slopes in $d$ are in $[a,b]$.
- At each $d$, the function is $L$-Lipschitz in Euclidean $z$.

Let row $i$ have fixed $z_i$, an admissible interval $[l_i,h_i]$ for its increment, and a required shared coordinate indexed by $g(i)$. Intervals are independently selectable in this theorem. Define $\beta(t)=\max(at,bt)$. For every ordered observation pair insert a directed edge $g(i)\to g(j)$ with weight

$$
w_{ij}(L)=H_{ij}+L D_{ij},\quad
H_{ij}=\beta(h_j-l_i),\quad D_{ij}=\|z_j-z_i\|_2.
$$

**Claim.** There exist one such field, one $r_u$ for each required coordinate and an admissible increment in each interval mapping to the required $r_{g(i)}$ if and only if every directed cycle has nonnegative total weight. Self-loops count. Parallel edges may be reduced to their minimum at fixed $L$.

**Proof.** Monotonicity and the two slope bounds give
$r_{g(j)}-r_{g(i)}\le w_{ij}(L)$ by comparing the upper endpoint at $j$ to the lower endpoint at $i$. Summing along any cycle cancels the coordinates. Conversely, when there is no negative cycle, shortest distances from a zero-cost common source give potentials $r$ satisfying every difference constraint. Define

$$
R(z,d)=\min_i\{r_{g(i)}+\beta(d-l_i)+L\|z-z_i\|_2\}.
$$

The minimum preserves the Lipschitz bound. Subtracting $ad$ or $bd$ makes every term respectively nondecreasing or nonincreasing in $d$, so both secant bounds survive the minimum. The term indexed by $j$ gives $R(z_j,l_j)\le r_{g(j)}$. All inequalities give $R(z_j,h_j)\ge r_{g(j)}$. Continuity supplies the required increment, including degenerate intervals. This proves the claim.

The graph step is the classical [difference constraints theorem, MIT 6.046J, pp. 5–6](https://ocw.mit.edu/courses/6-046j-design-and-analysis-of-algorithms-spring-2015/312f4a419009b58f8147b75975db4347_MIT6_046JS15_lec11.pdf#page=5). The envelope uses a [McShane-type asymmetric extension, Mustăța 2001](https://ictp.acad.ro/extension-of-semi-lipschitz-function-on-quasi-metric-spaces/). Indeed $\beta(t)=at+(b-a)\max(t,0)$ allows the common linear tilt to be removed. The proof here includes equality ties across contexts and interval-valued responses. No priority claim is made for these tools.

The least feasible constant is the positive part of the largest cycle ratio $-\sum H/\sum D$ for positive denominators. A negative sum of intercepts with zero total distance excludes every finite constant. The code first checks these zero-distance edges. It computes all one- and two-edge lower bounds, then increases the trial constant to the ratio of a violated cycle until a feasible potential is available. Each increase is strict and there are finitely many simple cycles. For every positive finite answer the saved cycle rules out smaller constants and the saved potentials construct the upper witness. At zero only the upper witness is needed. At infinity only the contradiction is available. Numerical updates ignore changes below $10^{-11}$ and a final feasibility check allows $10^{-8}$.

**Interpretation.** This is sharp for the enlarged monotone class with fixed visible inputs. Its lower bound also applies to each affine field with the same secant bounds. A nonlinear envelope may be feasible while an affine or neural field is impossible. Averages of separately decoded seeds need not have one common inverse. The chart bounds fix a scale convention. Rescaling the latent coordinate and both secant limits rescales the threshold. No empirical threshold here automatically refutes an unconstrained finite network. To reject a specified field from its smoothness, compare the lower bound to a valid *upper* bound on its inverse-field Lipschitz constant over the same domain, or test its actual residuals directly.

## A failure that every two-unit check misses

Take three vertices of an equilateral triangle of side one. At vertex one, A has increment one and B zero. At vertex two, B has one and C zero. At vertex three, C has one and A zero. Any pair of units can be represented with some finite smoothness. Together they force $r_A>r_B>r_C>r_A$. The graph has a negative three-edge cycle at zero distance.

Move every high observation by 0.02 along the first coordinate, keeping the low observations fixed. The cycle now forces $L\ge a/0.02$. Equality is feasible with all $r$ equal because every high and low observation is separated by at least 0.02. Even perfect compatibility can coexist with a constant response coordinate. The script checks both constructions by an independent primal linear program. It also tests exact repeats, intervals that touch at a single increment, $L=0$, and uncertainty in visible inputs.

## What the two studies can add

The geometry CSV compares the same matched units in seven designs.

| Scope | Coordinates required to agree |
|---|---|
| reference_repeat | The two reference rows of the same identifier. A large threshold here can arise without a change in the requested context. |
| within24, within26 | Only that year's own two observations per identifier. |
| three_ref24, three_ref26 | Both second contexts and one reference, retaining just one of the two potentially redundant reference rows. |
| two_coordinates | One shared field for both years, with separate latent coordinates for each identifier-year. |
| one_coordinate | One field and one latent coordinate per identifier across all four slots. |

A higher threshold for one_coordinate than two_coordinates quantifies a cost of requiring invariance across years at exact fit. A strictly larger all_cycles than pair_lower is evidence of a joint obstruction missed by isolated comparisons. The reported pair_drop_lower is the smallest remaining bound from cycles of length at most two after deleting any one connected registry block. It suffices to try blocks touched by one strongest short cycle because deleting any other block preserves that cycle. This is a robustness diagnostic. Blocks, overlapping assays and the selection of the reported variants preclude an independent-sample interpretation.

For reported mean uncertainties use rectangular sensitivity radii of zero, one and two times the supplied standard errors. A missing standard error excludes the entire identifier from the positive-radius rows. When needed a matching zero-radius subset is also shown. These are hypothetical tolerance sets. They provide no simultaneous coverage guarantee. With multiplier $k$, the radius in $d$ is $k(\mathrm{SEM}_h+\mathrm{SEM}_y)/20$. Each visible coordinate uses the larger transformed deviation at its two interval endpoints. Let $\rho_i$ be the Euclidean norm of these coordinate radii. Replacing $D_{ij}$ by $D_{ij}+\rho_i+\rho_j$ retains necessary inequalities. Several such enlarged distances may be jointly impossible. Moreover $d$ and $z$ share $y$. The positive-radius result is an **outer relaxation** and only a lower bound on required smoothness when visible readings vary. The saved potentials then solve the relaxed graph alone. Averaging within-year duplicate radii is a worst-case bound for the average under the declared boxes.

### The blind-input obstruction

The frozen blind interface sees the source function, protein and challenge increment without an indicator of the second background or year. Form $x$ by applying asinh to the three scaled readings. The observed comparison appends the two measured destination coordinates. Suppose a scalar predictor of the scaled destination increment is $K$-Lipschitz on that input. For a matched identifier, the two absolute prediction errors must sum to at least

$$
g_i=\left[|d_{i,24}^{\rm dest}-d_{i,26}^{\rm dest}|
-\epsilon_{i,24}-\epsilon_{i,26}
-K(\|x_{i,24}-x_{i,26}\|+\eta_{i,24}+\eta_{i,26})\right]_+ .
$$

Here $\epsilon$ is destination increment uncertainty and $\eta$ bounds input uncertainty. The increment enters the input through asinh, whose Lipschitz constant is one. The equal-identifier RMSE in original units on these two labels per identifier is at least $10\sqrt{\operatorname{mean}_i g_i^2}$. This follows by minimizing the sum of squared residuals given their absolute sum. Also report equal-component weighting. At unrestricted $K$, only unavoidable exact aliases contribute. Finite $K$ values 0, 1, 2 and 5 are sensitivities. They are independent of the inverse-field constant $L$. If no input pairs are forced to collide, this particular floor can vanish.

This bound applies to a **single** deterministic rule queried for both backgrounds with no distinguishing metadata. A separate rule per year, a supplied action identifier or a fresh reference measurement changes the question. A nonzero floor in this pooled check places no lower bound on the original disjoint external prediction score. Assay batch, a changed background and response noise are confounded between years.

## Why no number of inserted predicted cuts proves a path

For invertible charts $P_s$, the prescribed response transport $P_t P_s^{-1}$ cancels every inserted chart conditional on the same final visible state. A blind proposal $\hat t(s,d)$ therefore yields the direct function $P_{\hat t(s,d)}(P_s^{-1}(d))$. It can exploit regularity or compress data, yet the algebra adds no observation. Multiple actual measurements can rule out a common coordinate at a given smoothness or expose missing action inputs. They cannot make a canceled intermediate observable.

Even perfect fit to a finite set of transitions cannot guarantee global composition. Add a smooth antisymmetric scalar shift $b(s,t)$ inside the response coordinate and use $P_t(P_s^{-1}(d)+b(s,t))$. Choose a smooth bump supported near an unmeasured ordered pair, disjoint from all measured pairs and their reversals, then subtract its reversal. Identity, reversal and all measured pair outputs are preserved. A triangle crossing the bump on just one edge violates composition. A discriminating experiment needs linked, separately observed transitions under specified actions and timings, with a measured challenge at each relevant context. Evidence for biological history additionally needs distinct observed histories ending at matched visible states and common subsequent probes. The current overlap is a test of response compatibility across contexts, with no observed traversal of both second backgrounds in sequence.

## Reproduction

From EM12 run **python -B state_obstruction.py** once in the archive environment. The script requires NumPy, SciPy, the existing score and sources helpers, the registry metadata and the two verified workbooks. It reads no fitted weights or prediction outputs. Independent LP checks cover the synthetic examples and a fixed first six exact matches under each noise setting. Keep all witness arrays in studies/state_obstruction on the original host. Each witness records the coordinate indices, observation slots, edge intercepts and distances, potentials when feasible and the arrays needed to reconstruct the envelope. Only evidence/obstruction_geometry.csv, evidence/obstruction_alias.csv and evidence/obstruction_checks.json contain summaries. An infinite result appears as inf in the geometry CSV. The paired inputs come from the [2024 study](https://doi.org/10.1016/j.jcf.2024.02.006) and [2026 study](https://doi.org/10.1016/j.jcf.2026.08.010).
