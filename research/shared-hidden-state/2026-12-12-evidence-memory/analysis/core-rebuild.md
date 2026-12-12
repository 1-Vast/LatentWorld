# Can an RNA population predict the response of its descendants?

Design for the old 64-gene training graph. The proposal reads the initial cell bag once, saves a population state at each observed clock, and accepts the next action only after the save. Its strongest test asks whether the **same saved prefix** predicts how two independent groups will differ in their responses to the same pair of suffixes. This is a modeling proposal. The [operator](../ustat_state.py) and [independent checks](../ustat_check.py) use four programs. No training result is implied.

## What actually needs to improve

In the [natural differentiation study](../../2026-12-11-end-to-end-pretraining/REPORT.md), endpoint RMSE was 0.20407 with frozen coordinates and shared dynamics, 0.22199 with full joint training, 0.20307 with the same-width direct predictor and 0.20096 with a training mean. Swapping the starting donor damaged the joint model despite its poor absolute performance. In the [WM989 RNA study](../../../multistep-intervention/2026-12-11-clonal-rna-branch-flow/REPORT.md), held-route prediction of clone-specific response differences scored 0.66625 after measuring 16 markers at the cut. Predicting a common response scored 0.65875. In [LARRY](../../2026-12-11-clone-conditional-flow/REPORT.md), selecting the common reference on matched two-arm support brought its error to 0.29008 against 0.36877 for the reference flow. A state can depend on the start, change after an action and still fail the interaction test.

The structural bet here is narrow. At a fixed clock and action, frequencies of **distinct pairs** of starting programs may explain reproducible variation beyond every affine function of the program mean. Require the same rules at each recorded edge, including when a second action arrives late. The earlier [coarse partition](../../2026-12-11-predictive-partition/REPORT.md), [quadratic readouts](../../2026-12-11-held-query-allocation/REPORT.md) and [adaptive controllers](../evidence/pooled-card.md) motivate explicit controls. The new restriction concerns which *input indices* may be reused when two transitions compose. It can change the prediction even with the same kernel, same observed mean and same number of inputs.

### Origins and limits of the transfer

* Tokar and Sanner, [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/93c936b9e492def9c00782cab79dbc6d-Abstract-Conference.html), [§5.1, Eq. 4](https://arxiv.org/pdf/2602.04941#page=4), motivate aggregation over tuples of distinct set elements. Use stochastic multilinear maps so the required moments can be propagated explicitly. Their learned invertible mean and approximation results do not establish closure here.
* Park and Kim, [EMNLP 2025, Fig. 1 and Eq. 2](https://aclanthology.org/2025.emnlp-main.1694.pdf#page=4), analyze collapse of conditional rule distributions in neural grammars. Our conditional direction differs. Inspect the outgoing rows, their occupancy and distinguishability, even when the training loss falls.
* Bar et al., [CVPR 2025, time and action ablation](https://openaccess.thecvf.com/content/CVPR2025/papers/Bar_Navigation_World_Models_CVPR_2025_paper.pdf#page=6), motivate separating elapsed time and action. Keep identical clocks in the branch test and explicitly include a clock-only predictor.
* Quadratic stochastic operators have a long history, reviewed by [Ganikhodzhaev and Rozikov, §1](https://arxiv.org/pdf/0902.4207#page=1). Sampling distinct tuples follows [Hoeffding, 1948, §§1 and 5](https://doi.org/10.1214/aoms/1177730196). The claim to test is the usefulness of the resulting finite-order state and its restrictions in these assays. None of these papers supplies evidence of physical cell interactions here.

## Fixed observation and action contracts

Use [initial_state](../../../../src/world/model.py) once. Keep the 64 input genes, ordering, library normalization, valid mask and fixed 16-dimensional per-cell representation. Before any averaging, map each valid cell to four probabilities, for example

$$
x_{ik}=\operatorname{softmax}_k(-\|z_i-c_k\|^2/\tau),\qquad p=E[x_i\mid\text{group}].
$$

Fit prototypes and temperature within allowed training data with equal weight per physical group. Freeze the entire map for the first test. Run identical cells through the same map regardless of their future route. Exclude donor IDs, treatment labels, sample IDs and query-wide centering from the cell map. A contextual cell embedding using other cells in the query preserves the algebra on a fixed bag but loses the independent-sampling interpretation. If only a population mean is available, its powers define a separate plug-in baseline. Distinct tuples cannot be recovered from that mean.

Use one metadata network for all intervals, for example a small MLP taking the contemporaneous action descriptor, dose, recorded elapsed hours and event type. Give it the natural null event as well as apply and continue. Never infer a withdrawal interval from missing metadata. Use the same legal descriptor fields in direct models. Keep its logits independent of query RNA, hidden state, sample size, future labels, batch identifiers and endpoint keys. This restriction makes the moment calculation exact for fixed rules. A descriptor can still identify a dataset or a clock. Measure that shortcut directly.

For a common decoder fit four RNA anchors $D_k$ on training data, for example weighted means of per-cell log-normalized expression using $x_{ik}$ and equal group weighting. With $q$ the read state, predict $qD$. This is a convex mixture on the chosen measurement scale. Signed latent coordinates and logits are allowed, while program probabilities and kernel rows must be nonnegative and normalized. Optional paired anchoring gives $y_{\rm base}+(q-q_{\rm ref})D$ with an allowed starting measurement or training reference. That residual may be negative. Record any clipping as a separate readout and expose the same bypass to every control. Use a latent-only test first. The four anchors span at most three RNA contrast directions. Measure the training-defined projection residual on held contrasts before attributing a failure entirely to dynamics.

## One quadratic rule with a testable constraint

For interval $\nu$, use ten upper-triangular rows of logits, each softmaxed over four output programs. Denote them by $C_{ij}=C_{ji}$, set $A_i=C_{ii}$ and fix $\lambda=1/4$ for the primary test. With $\bar A_{ij}=(A_i+A_j)/2$,

$$
F_\nu(p)=(1-\lambda)pA+\lambda\sum_{ij}p_i p_j C_{ij}
 =\sum_{ij}p_i p_j B_{ij},\qquad B_{ij}=(1-\lambda)\bar A_{ij}+\lambda C_{ij}.
$$

The diagonal tie fixes a redundant decomposition. Given the effective quadratic coefficients, $A_i=B_{ii}$ and, for a fixed positive $\lambda$, each off-diagonal $C_{ij}$ is uniquely determined. A symmetric stochastic table $B$ is feasible in the closed model exactly when

$$
\lambda\ \ge\ \max_{i<j,k:\bar A_{ij,k}>0}\left(1-\frac{B_{ij,k}}{\bar A_{ij,k}}\right)_+ .
$$

This follows entrywise by solving for $C$. Its rows already sum to one. Finite softmax logits approximate boundary zeros. At $\lambda=0$ the constraint reduces to the affine parent. At one the entire quadratic class is available. The fitted response alone cannot pin down a biological fraction of interacting cells. At fixed $p$, the deviation from the affine parent in total variation is at most $\lambda(1-\sum_i p_i^2)$ due to the tied diagonals.

Positivity alone allows amplification. For a row-stochastic table let $\delta$ denote the largest pairwise row distance in total variation. Then

$$
{\rm TV}(F(p),F(q))\le[(1-\lambda)\delta(A)+2\lambda\delta(C)]\,{\rm TV}(p,q).
$$

Apply the stochastic contraction bound separately to the two terms and telescope the product measures. Monitor the product of these bounds along a route, row divergences weighted by training occupancy, singular values of centered responses, and the spread of held predictions within a clock. A bound above one is inconclusive. Near-identical rows erase donor information. Treat shrinkage towards the affine parent as a training-only choice and compare to the exact affine solution. For the broader dependence of set stability on distance and aggregation, see [Nikolentzos and Skianis, ICLR 2026, Theorem 3.4](https://proceedings.iclr.cc/paper_files/paper/2026/file/d9336f158d53f42537f25ab57db7aa06-Paper-Conference.pdf#page=6).

## Distinct-cell state and the stopping rule

For $1\le r\le4$ store ordered symmetric moments

$$
U_r=\frac{1}{(n)_r}\sum_{\text{distinct }i_1,\ldots,i_r}
  x_{i_1}\otimes\cdots\otimes x_{i_r},\quad (n)_r=n(n-1)\cdots(n-r+1).
$$

The tensors occupy 340 floats per bag in dense form. There are 69 distinct symmetric entries before normalization and marginal constraints. On receiving the $j$th valid cell, a uniform subset of size $r$ includes it with probability $r/j$. Combine the old subset average and the previous order with the new cell appended, updating orders in reverse and symmetrizing once at the end. Masked padding never counts. The resulting initial tensors are positive measures of mass one. The second moment satisfies

$$
U_2=\frac{n^2 U_1^{\otimes2}-\sum_i x_i^{\otimes2}}{n(n-1)}.
$$

The positive recursion avoids subtractive cancellation. Two bags with half of the cells hard in each of two programs versus all cells split equally between those programs have the same mean. For distinct draws the probability of program one twice is $(n-2)/(4(n-1))$ in the first and $1/4$ in the second. This is a finite-bag correction. Under conditional iid sampling both estimate the same population functional when $p$ agrees. Include the with-replacement predictor to isolate that distinction.

For $K^1=A$, $K^2=C$, $w_1=1-\lambda$, $w_2=\lambda$, advance by contracting consecutive input axes and retaining unnormalized tensors

$$
U'_r=\sum_{m\in\{1,2\}^r,\ \sum_j m_j\le4}
\left(\prod_j w_{m_j}\right)
\left(\bigotimes_j K^{m_j}\right)[U_{\sum_j m_j}].
$$

Each summand uses disjoint starting indices for all output slots. After one edge, orders one and two are exact. After two edges, the root remains exact. Exactness means the arithmetic average over trees drawing all required leaves without replacement, on this finite bag. Under independent identically distributed cells conditional on the group and fixed rules independent of the query, $E[U_r]=p^{\otimes r}$, hence the expected two-edge root is $F_2(F_1(p))$. Shared culture, selection, cell duplication and donor-adaptive preprocessing can break that interpretation. The result concerns the forward estimator. Squaring its residual can still favor lower variance and does not yield an unbiased population training loss.

**Small counterexample.** Take hard binary inputs and a pure binary rule emitting one exactly when both inputs equal one. The population two-step output is $p^4$. With $k$ positives the distinct estimate is $(k)_4/(n)_4$. For four fair draws its expectation is $1/16$, while plugging in the measured mean gives $E[(k/4)^4]=680/4096$. With fewer than four binary observations the expectation of any statistic has polynomial degree at most three. No universally unbiased estimate of this response exists then. The implementation requires at least four valid starting cells per bag. A one-edge root alone would need only two. With ten cells and a bounded order-four kernel the crude iid variance bound per coordinate is $1/(4\lfloor n/4\rfloor)=1/8$, by averaging independent disjoint blocks over random permutations and applying Jensen. Enumerating tuples supplies no additional biological replicates.

**Later edges.** Start with $G_0(s)=s$ and iterate $G_{t+1}=(1-\lambda)G_t+\lambda G_t^2$. The retained mass of order $r$ is the sum of the coefficients through degree four of $G_t(s)^r$. The discarded terms cannot return because no edge decreases the number of input slots required. Let $w$ be the root mass. At the population level the full answer equals $wq+(1-w)b$ for the normalized retained root $q$ and a probability vector $b$. Thus the truncation error in total variation is at most $1-w$. The corresponding gene error is bounded by $(1-w)(\max_k D_{kg}-\min_k D_{kg})$. This excludes sampling noise, model error and measurement error. For finite bags the same decomposition with all distinct draws requires enough cells for every omitted term. At depth three a pure binary rule has zero retained mass. At zero binary probability all masses stay one. Report the bound at each depth and stop claims when it exceeds the prespecified error tolerance. A normalized root cannot replace the stored state. Restarting from its powers reintroduces index collisions. Repeating an interval model on finer clocks also assumes an unverified semigroup law.

**What can a small bag change?** Write $a_r=[s^r]G_t(s)$ for $1\le r\le4$. Draw a retained tree, then draw cell indices uniformly with replacement. Conditional on having no collision at fixed $r$, its output law agrees with the distinct estimator. Consequently, for the same fixed tables and normalized retained trees,

$$
{\rm TV}(q_{\rm distinct},q_{\rm powers})\le
   \frac{1}{w}\sum_{r=1}^{4}a_r\left(1-\frac{(n)_r}{n^r}\right).
$$

A single changed cell can affect only trees including it. Coupling the other leaves identically gives a sensitivity bound $\sum_r r a_r/(nw)$ in total variation. For exactly two steps this becomes $(1+\lambda)^2/n$. Both bounds require unchanged logits and per-cell encodings for the remaining cells. Implement the power control by forming the outer powers of the observed mean through order four, then running the identical contractions. First compare at fixed weights to test numerical scale, then refit under identical budgets to compare prediction. A difference exceeding the collision bound at fixed weights signals a bug or an extra input path.

## Separating curvature from labels and sampling noise

For one edge on an initial bag, marginal consistency gives the exact identity

$$
U'_1=U_1 A +\lambda\sum_{i<j}2U_{2,ij}(C_{ij}-\bar A_{ij}).
$$

Within one action and clock let $X$ contain $U_1$ and legal nuisance columns, and $V$ the six entries $2U_{2,ij}$ for $i<j$. The training residual design $(I-XX^+)V$ removes every affine program response, including constants. Its rank must be six for unconstrained interior identification of all six curvature rows given full state readout. At least ten independent bags are required when $X$ has rank four. With deficient rank a query linear functional is identified for the corresponding unconstrained fit only if its full design row lies in the training row space. Include measurement error and the fixed decoder when interpreting identifiability. Ridge and sharing across actions impose extra assumptions. Neither proves rank.

A sharper diagnostic distinguishes latent variation from noisy design rank. Let $\psi(p)$ denote the ten degree-two Bernstein terms, each $p_i p_j$ multiplied by its unordered multiplicity $m_{ij}$. Under the iid conditions, estimate their population Gram matrix by averaging $m_{ij}m_{kl} U_{4,ijkl}$ across training bags. The cross moment with independent target measurements $Y$ uses $m_{ij}U_{2,ij}Y$. If labels share cells with the source or encode composition-dependent selection, justify conditional independence separately. Corrected Gram estimates may be indefinite. Inspect signed eigenvalues and stability across independent groups before regularizing. A two-edge test additionally needs held variation beyond the full quadratic design. A degree-four corrected Gram would require eight distinct cells. The four-order certificate alone cannot validate that rank.

For suffixes $a,b$ and matched groups $g,h$ define

$$
T_{gh}=(Y_{g,a}-Y_{g,b})-(Y_{h,a}-Y_{h,b}).
$$

A common action offset vanishes exactly. Compare to zero, action-specific affine slopes and the full direct controls below. In a held menu with common support, centering each observed and predicted suffix difference by its own across-group mean is an equivalent scoring device up to a known scale for squared loss. These means belong only in scoring. A predictor can never use other held outcomes. Balance independent groups before menus and studies, retain factual and cut errors, cluster uncertainty at the original assignment or culture level and show leave-group-out sensitivity. Shared wells and libraries limit causal claims even when clone IDs match. An action label can still select a different slope for each state. This makes the affine competitor essential.

## A direct model can reproduce every two-edge prediction

Let $B^1,B^2$ be the effective tables. For a sorted tuple $i,j,k,l$ use the coefficient

$$
D^{*}_{ijkl}=\frac13\sum_{(uv)(wz)\in\{(ij)(kl),(ik)(jl),(il)(jk)\}}
  \sum_{r,s} B^1_{uv,r}B^1_{wz,s} B^2_{rs,:}.
$$

Each row is stochastic. In the expression above the three pairings refer to **positions**, with repetitions retained even if labels coincide. Symmetry of $U_4$ and marginalization of unused slots show that its contraction with these 35 rows, weighted by tuple multiplicity, exactly equals the two-step root. The compiled direct evaluation has equal gradients through the initial soft assignments and both tables. A free degree-four head has 105 row degrees of freedom versus at most 60 for the two tables at a fixed schedule. This containment rules out a claim of fundamentally higher endpoint expressivity. A deterministic predicted cut also cannot add information conditional on its inputs. Potential benefits are data efficiency, transfer of an edge to an unseen route, credible cut supervision and cheap reuse after a late action.

| Arm | What to match and what can fail |
| --- | --- |
| Shared rollout | Train on actual middle $U_1,U_2$ and terminal $U_1$ plus matched RNA losses. Save all four tensors once, clone a read-only copy for each suffix and check reverse branch order. Give only the current interval to the rule network. |
| Matched direct reset | Use the same two calls, program map, head size, optimizer, losses and supervised labels. Predict the auxiliary cut as above. The terminal call reads the original bag moments with access to both interval descriptors. Allocate the same two descriptor slots in both networks and mask unused history in the rollout. This resets state and preserves the same forward contractions. |
| Endpoint-only factorization | Retain the same propagation with cut losses removed. Also train a reset version under this reduced supervision. These arms test the contribution of measured cut semantics. |
| Free Bernstein direct | Fit 35 independent stochastic rows per metadata output using the complete initial fourth moment and full schedule, with the same auxiliary cut labels. Compare both an equal-budget hidden width and an unrestricted version. Include the exact compiled direct result as an equality check. |
| Simpler controls | Matched support mean, clock and action only, fixed starting state, affine parent, with-replacement powers, direct regularized regression on the same programs and a full-input direct model. Restrict every fitted reference to legal training support. |
| Broken correspondence | Permute donors only within a matched block and clock, retaining complete trajectories. Separately permute programs at the cut without changing the next kernel. Simultaneously relabeling the state, kernels and anchors must leave outputs unchanged. A destructive permutation alone cannot prove usefulness. |

Measure trainable parameters, backward operations, tuning trials, examples seen, device time and memory. Equal contraction count leaves different gradient paths. Match the optimization and label budgets, then repeat under a fixed total compute ceiling. Preserve identical validation selection and run seeds. Compare savings for several suffixes separately from single-route accuracy. A compiled direct evaluator may also cache work.

## Training stages, biologically available tests and stopping criteria

1. **Observation.** Follow the [project data definitions](../../../../DATASETS.md) for the static pretraining and gene panel. Fit the four program anchors only with legal source data. Inspect occupancy and soft-assignment stability under cell subsampling. Record whether the encoder is a frozen checkpoint or a new training-only projection. Never pool unrelated assay schemas merely because they both contain 64 columns.
2. **Natural and exposed edges.** Use Cuomo adjacent 24-hour edges and Jerber 456 and 528 hours with whole donors and pools held together. Use the same rule network for exposure data, separating true pretreatment starts from time-matched vehicle references. The latter define reference-to-treated prediction. In sci-Plex A549 the 24-to-72-hour edge is 48 further hours of the same exposure. Hold a compound out of all stages if evaluating unseen compounds. One-edge labels use separate cell bags at either time, with no fabricated cell correspondence.
3. **Two-edge fitting.** Mix one-edge and two-edge batches, balancing studies, groups and clocks. Supervise only exact orders. For a measured middle bag with at least two cells, a second-order target can be constructed separately using the displayed formula. The provided full-state initializer always requires four. Use the same inclusion rule across arms, record every loss denominator and count each biological group once when weighting repeated windows. Contrast natural-only, exposure-only and shared training on each eligible family. Use disjoint validation families for temperature, shrinkage, early stopping and loss scales. Check worst-family error, seed variation, near-zero curvature, over-contraction and loss of cut fidelity. Exclude reused development studies from claims of blind transfer. Replaying a prefix with many suffixes adds labels and also changes its training weight. Preserve one total prefix weight per group. Fit adjacent edges on measured training cuts as a separate auxiliary task, then score the open route without refresh.
4. **Delayed action.** [WOT](../../2026-12-12-mass-transition/PROTOCOL.md) permits a genuine D6 to D8 prefix, then two recorded suffixes. Start with D10 for the exact two-edge test. Each target run supplies only one D6 population. This tests group contrast and clock alignment. [WM989](../../../multistep-intervention/2026-12-11-clonal-rna-branch-flow/PROTOCOL.md) has seven matched branch pairs and 47 clones at the earlier two-cell threshold. Recount eligible input bags at four cells, verify gene identities and preserve the historical marker versus scoring split if used. Its measured D28 cut gives a one-edge RNA start. Pretreatment barcode abundance cannot supply a missing RNA prefix. [LARRY](../../2026-12-11-clone-conditional-flow/REPORT.md) has 44 historical D2 clones with two D6 outcomes, and 15 with D4 measurements in both already assigned arms. Treat D4 as action-specific. Recount before using four-order states. These datasets establish different parts of the question. A full test needs several independently varying precursors with measured RNA before a common prefix, actual sister outcomes under the same suffixes and a measured cut.
5. **Decision.** Stop the mechanism claim if eligible groups vanish, corrected rank lacks stable support, action-only or affine controls explain the interaction, the cut cannot be forecast, or a matched direct method is as accurate on independently held routes. If only factual means improve, report that narrower result. If only measured refresh helps, report a conditional one-edge prediction. No individual counterfactual, treatment choice, physical interaction or uniquely identified biological program follows.

## Implementation contract

[ustat_state.py](../ustat_state.py) exposes batch-first PyTorch functions in float32 or float64. The state consists of four tensors with one through four axes of width four after the batch axis. Serialize those tensors alongside clock, program ordering, feature schema and checkpoint identity. Keep this as an opt-in adapter to the existing world API. Do not pass its tensors through a mean-only population summary.

| Function | Contract |
| --- | --- |
| **initial(prob, valid=None)** | Probabilities of shape [B,N,4] and optional Boolean mask [B,N]. Each bag has at least four valid cells. |
| **step(state, logits, pair=.25)** | [B,10,4] upper-triangular rows in lexicographic order. Returns all unnormalized moments. |
| **mass(state), read(state)** | Retained root mass [B] and conditional root probabilities [B,4]. Reading zero retained mass raises an error. |
| **rna(state, anchors, base=None, reference=None)** | State or [B,4] probabilities, anchors [4,G] or [B,4,G]. Supply both optional tensors or neither. |
| **two_step(start, first, second, pair=.25, direct=False)** | Returns middle and terminal states. In the reset arm the caller supplies a separately predicted schedule-conditioned second table. |
| **compose(first, second, pair=.25)** | Returns [B,35,4] stochastic rows for the exact direct evaluator. |
| **bernstein(state, logits, probs=False)** | On an initial state, uses sorted four-tuples in lexicographic order. Set **probs=True** for compiled coefficients. |
| **permute(state, order)** | Apply the same new-to-old index order along every categorical axis. |

Run **python -B ustat_check.py** from EM12. The [synthetic checks](../ustat_check.py) independently enumerate distinct indices and all legal arity patterns, compare compiled and sequential outputs and derivatives, check float64 directional finite differences, test padding, relabeling and broken alignment, and verify the truncation bound on homogeneous bags through eight intervals. They write **evidence/ustat_checked.json** with errors and file hashes. These checks establish numerical agreement only.

The [archived synthetic run](../evidence/ustat_checked.json) records 123 comparisons per dtype on PyTorch 2.5.1. The maximum absolute differences were $2.22\times10^{-16}$ in float64 and $1.19\times10^{-7}$ in float32. The largest float64 gradient discrepancy between the sequential and compiled forms was $2.78\times10^{-17}$. With $\lambda=1/4$ the omitted masses at depths three, four and eight were approximately 0.0253, 0.0952 and 0.5498. A signed residual of order machine epsilon at depth two is floating-point roundoff.
