# Do six nonlinear directions survive distinct-cell correction?

[ustat_rank.py](../ustat_rank.py) audits **training inputs only** for the [quadratic population update](core-rebuild.md). A noisy bag can make all six nonlinear columns appear independent even when every population has the same composition. Three separate quantities address the observed design, its sensitivity to a single donor and the support of the underlying population design under additional assumptions.

## Caller contract

Run **check()** once and retain its returned dictionary. For each fixed action, clock, dose, event and other shared rule inputs call **rank_audit(state, identity)**, keep the full report in the study directory, and export **summary(report)** for local inspection. All three functions return JSON-compatible data. No identity or RNA value is serialized by this module.

* Supply a [State](../ustat_state.py) of initial distinct-cell moments in float64. Order $r$ has shape $[N,D,4,\ldots,4]$ with $r$ program axes. $D$ may be 16 or 64. A row represents one source bag of at least four valid cells. Repeated occurrences of the same source across training windows must be deduplicated upstream. The function cannot infer cell counts or recover physical IDs from moments.
* Supply one stable scalar ID per row. The $G$ distinct IDs have equal weight and the $n_g$ cultures within ID $g$ share it equally. Keep all cultures of one donor together. For correlated pools spanning donors, use the independent connected component as the ID or restrict interpretation to a design diagnostic. Repeated cultures can supply different design rows while contributing only one cluster. The output **n** counts source bags and **groups** counts supplied clusters.
* Use starting states only. A propagated state may have lost mass or marginal consistency. A fresh assay at a cut defines a separate measurement budget. Condition on any allowed metadata that select different rule tables. If metadata vary within a block, a pooled rank cannot establish support for each table.
* The **conditional** fields have a probability interpretation only for independent groups, conditionally iid cells within each bag, fixed sampling and inclusion rules, and a cellwise encoder fixed independently of the audited samples. A map fitted on these same source cells, batch normalization using the query bag, or outcome-dependent source selection invalidates that interpretation in general. In such cases use the fields as sensitivity diagnostics. If desired, freeze on one set of groups and audit a separate training subset once. Pooling overlapping cross-fitted models does not restore independence.

## The observed design

For each axis let $X$ contain the four columns of $U_1$. Let $Q$ contain the ten unordered degree-two Bernstein features $q_{ij}=m_{ij}U_{2,ij}$ for $i\le j$, with $m_{ii}=1$ and $m_{ij}=2$ for mixed pairs. Let $V$ be the six mixed columns. Marginal consistency gives $X_i=q_{ii}+\tfrac12\sum_{j\ne i}q_{\min(i,j),\max(i,j)}$. Thus $[X,V]$ is an invertible linear change of basis of $Q$. The constant column already lies in $X$.

For weights $W_{bb}=1/(G n_{g(b)})$, compute the SVD of $W^{1/2}X$ and project $W^{1/2}V$ off its retained left singular vectors. The rank of this residual measures empirical variation beyond an arbitrary affine program response. The code uses an absolute cutoff of $10^{-12}$ for eigenvalues of normalized Grams and the same cutoff for squared singular values. This is a numerical tolerance. Weak singular directions and stability under deletion matter even when the tolerance permits full rank. Near the cutoff a nonorthogonal change of basis can change a numerical rank.

**Necessary conditions.** Four affine and six nonlinear directions together require at least ten rows and full rank of $[X,V]$. When the affine span has rank four, a residual rank below six rules out unrestricted recovery of all nonlinear coefficients from this observed design. If only one row is available, the residual vanishes. Replicating axes, training windows or cells does not create independent groups. Holding a program rule fixed across axes or actions imposes a different model. This per-axis audit cannot validate or disprove such pooling. Even full design rank leaves decoder rank, target noise, coordinate conventions and generalization unresolved.

## What the fourth moment corrects

Let $p_b$ be the unobserved population mean in bag $b$, and $\psi_{ij}(p)=m_{ij}p_i p_j$. Define the ordinary and distinct-cell Gram contributions

$$
P_b=q_bq_b^\top,\qquad H_{b,ij,kl}=m_{ij}m_{kl}U_{4,ijkl}.
$$

The four slots in $H_b$ are distinct cell indices even when the program labels coincide. Conditional iid sampling and a fixed encoder give

$$
E[H_b]=\psi(p_b)\psi(p_b)^\top,\qquad
E[P_b-H_b]=\operatorname{Cov}(q_b).
$$

The conditional expectation integrates cell sampling only. This is the [U-statistic principle](https://doi.org/10.1214/aoms/1177730196). Average contributions first within group, then equally across groups, obtaining $P,H$. The correction keeps the same population weighting. The eigenvalues of $H$ may be negative and the observed difference $P-H$ need not be positive semidefinite. Keep the full signed spectrum. The code neither clips eigenvalues nor inverts the corrected nuisance block.

**Counterexample.** Enumerate all $4^4$ ordered bags of four independent uniform hard program labels. The population mean is the same in every case. Empirical $Q$ spans all ten directions because the enumeration includes four pure bags and six two-type mixtures. The residual rank is six. Averaging $H_b$ over this exact sampling distribution gives $\psi(p)\psi(p)^\top$ of rank one. The enumeration is a calculation of an expectation. It supplies no new donors. A separate bag with labels $0,0,0,1$ has the ordered pair-of-pairs probabilities $H_{00,01}=H_{01,00}=1/2$ and a negative eigenvalue of $-1/2$.

## Sensitivity to deleting one group

Each leave-one-group-out calculation removes all its cultures and rebalances the remaining groups. Record the lowest rank of $P_{-g}$, the lowest positive eigenvalue **count** of $H_{-g}$ and the maximum spectral norm change in $H$. A stronger diagnostic uses

$$
\rho=\max_{M\in\{P,H,P_{-g},H_{-g}\ \forall g\}}\|M-H\|_{\rm op},\qquad
s=\#\{j:\lambda_j(H)>\rho+10^{-12}\}.
$$

The span of those $s$ eigenvectors has strictly positive quadratic form in every listed matrix by the Rayleigh bound. At most four dimensions can be affine. **stable_curvature** reports $(s-4)_+$, a common positive-subspace diagnostic modulo affine directions. This can be zero even if every deletion retains full empirical rank. It is deliberately conservative. The signed corrected matrices need not be Grams, so this field alone cannot establish population support. Deletion fields are null for one group.

## Conditional lower bound from the matrix logarithm

This additional test is derived here for the fixed set of source populations. Let $H_g$ be the within-group average. For each axis set $M=G^{-1}\sum_g E[H_g]$ and $r=\operatorname{rank}M$. Every $H_g$ is symmetric, nonnegative entrywise and sums to one. For a real unit vector $v$, $v_i v_j\ge-1/2$, so $\lambda_{\min}(H_g)\ge-1/2$. Fix $c=1.9$ and compute

$$
T=\sum_{g=1}^G \log(I+cH_g),\qquad b=\log(10D/0.05).
$$

Here log is a matrix function evaluated on eigenvalues. Let $k$ count eigenvalues of $T$ strictly above $b$ with the numerical tolerance added. Under the assumptions in the caller contract, simultaneously across this block's $D$ axes with probability at least 0.95,

$$
r\ge \min(k,N),\qquad
\operatorname{rank}\big(\text{population nonlinear residual}\big)\ge(\min(k,N)-4)_+.
$$

The population residual uses the true means in place of the measured moments. The second inequality follows from the same change of basis and at most four affine columns. **conditional_rank95** and **conditional_curvature95** report these lower bounds. There is no assertion of a minimum effect size. A zero lower bound is inconclusive. A positive result does not identify which individual coefficient is estimable.

**Proof.** Work conditionally on all fixed source populations. Each $E[H_g]$ is positive semidefinite. If $r<10$, let the columns of $R$ form an orthonormal basis for the fixed nullspace of $M$. Then every $R^\top E[H_g]R=0$, since a sum of positive semidefinite matrices can vanish only if each vanishes. Set

$$
K_g=\log(I+cR^\top H_g R).
$$

Operator concavity of the logarithm gives $R^\top T R\preceq\sum_g K_g$ by the [compression form of Jensen's operator inequality, Hansen and Pedersen, Theorem 2.1](https://arxiv.org/pdf/math/0204049#page=3). In particular, the logarithm inequality also follows by integrating the compression inequality for the inverse of a positive matrix, which follows from a Schur complement. With eigenvalues in descending order, the minimax principle gives $\lambda_{r+1}(T)\le\lambda_{\max}(\sum_g K_g)$.

Because $E[\exp(K_g)]=I$, the [Golden–Thompson inequality, given in Tropp, Eq. 2.6](https://arxiv.org/pdf/1004.4389#page=8) and independent groups imply, conditionally on the previous groups with $S=\sum_{j<g}K_j$,

$$
E[\operatorname{tr}\exp(S+K_g)\mid S]
\le \operatorname{tr}\big(\exp(S)E[\exp(K_g)]\big)
=\operatorname{tr}\exp(S).
$$

Iterating yields an expected trace at most $10-r$. Markov's inequality bounds the probability of $\lambda_{r+1}(T)>b$ by $(10-r)e^{-b}$. If $r=10$, an overstatement is impossible. A union bound handles all $D$ axes, even for strongly correlated axes. It does not cover repeated choices of encoder, fold, clock, action, test block or $c$ after inspecting results. The joint guarantee applies to one prespecified block only.

**When no signal can clear this test.** The sum of positive eigenvalues of each $\log(I+cH_g)$ is at most $c$. Indeed $\log(1+cx)\le cx$ for positive $x$, and the nuclear norm of $H_g$ is at most the sum of its nonnegative entries by decomposition into single-entry matrices. The sum of positive eigenvalues is subadditive by its variational formula. Thus $k b<cG$ whenever $k>0$. Any positive curvature lower bound requires $G>5b/c$, and all six require $G>10b/c$. The report exposes these optimistic minimum counts. They are specific to this conservative test. They are not sample size requirements for fitting a predictor.

## How to use the report

* **full_design_axes** counts axes with four affine and six residual directions. **negative_axes** counts axes with at least one corrected eigenvalue below the negative tolerance. **deletion_fragile_axes** counts axes where dropping a group reduces empirical Bernstein rank.
* **by_axis** holds the singular values and signed eigenvalues for independent review. The compact summary gives minima, medians and maxima across axes. Eigenvalue arrays are ascending. Residual singular values are descending.
* If the empirical rank fails, report the missing dimensions. If it passes while the correction is indefinite or deletion is fragile, restrict the conclusion to predictive utility. Even favorable support diagnostics require actual held responses, group-matched affine and direct controls, and late-action tests.
* **check()** includes the enumeration above, a fully supported ten-point design, row and program permutations, repeated cultures of one donor, deletion of a required direction, a one-group indefinite example and a high-support deterministic fixture. The fixtures exercise the algebra and JSON conversion. They do not establish that the sampling assumptions hold for any biological panel.
