# A finite-clock test with disjoint RNA endpoints

**Most useful test.** In the two cytokine tables, subtract the second cytokine from the first separately for HIT1 and HIT2 within each donor. Call those vectors \(D_S,D_J\). Under the [rank-one relaxation model](gram-theory.md) there is a single scalar \(r\in(7,193)\) for which the donor columns of \(D_J-rD_S\) have rank at most three. This uses four different libraries, no control measurement and no fitted initial RNA. Including the two distinct early-only libraries yields a stronger rank-two test with a second constrained coefficient. The prediction is falsifiable even if the forcing vector differs arbitrarily between donors. Requiring a stable forcing contrast within a donor is crucial.

## What the table contains

[Le et al., Molecular Omics 2025, Methods and Fig. 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12519785/) describe a 24 h early exposure, 48 h rest and 4 h challenge. The [GEO treatment record](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8265733) places the single late exposure on the day of re-exposure. The [sample audit](three-leg-scout.md) maps [GSE267418](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE267418) to five donors, each supplying seven libraries. Use the same donor key across the two tables and count the common CTRL1 once. Let \(A,B\) denote a fixed order of the two cytokines. For either \(i\), write

| Symbol | Measured library | Assigned schedule |
| --- | --- | --- |
| \(C\) | CTRL1 | No exposure |
| \(H_i\) | CTRL2 for \(i\) | Early only |
| \(S_i\) | HIT1 for \(i\) | Late only |
| \(J_i\) | HIT2 for \(i\) | Early and late |

The notation \(J_i\) here denotes a library. Define \(D_H=H_A-H_B,\ D_S=S_A-S_B,\ D_J=J_A-J_B\) per donor. The three differences share no libraries. They still share donors, and preparation or normalization can correlate their errors. The two tables do not contain an \(A\to B\) challenge, an observed prechallenge RNA state or a longitudinal trajectory of one culture.

The paper describes CTRL2 after 48 h rest. That wording does not establish whether collection included the final 4 h of control medium. Let \(R\) be the total natural time from early withdrawal to CTRL2 collection. Use \(R=48\) and \(R=52\) as prespecified sensitivity cases unless an explicit collection record resolves the timing. The first test below is invariant to both control collection times. Any same-terminal factorial interpretation requires matched clocks. For each of the three paired differences the two cytokine schedules must have matched observation times.

## Model assumptions and the first restriction

Take the fixed gene log expression vector itself as the visible level. A common fixed linear projection also preserves the output rank relations. A nonlinear decoder trained separately on the four conditions need not. For each donor assume a common initial state across assignments, the same natural rate law, and the segment equations
\[
 \dot h=-[\gamma I+(\kappa_i-\gamma)u_i u_i^\top]h+(b_{i,d},0),
 \qquad \dot y=Ph,\qquad Pu_i=k_i .
\]
The natural mode is \(0\). All rates and directions are shared across donors. Allow the \(D\)-dimensional forcing \(b_{i,d}\) to depend on both donor and action. Its contrast to natural forcing must repeat at the two exposures. Assume no condition-specific reset of the rate on washing, no subsequent history-dependent change of forcing and common units throughout. Natural drift identical across both cytokine arms only cancels when it enters their projected equations identically. All claims concern noise-free means on the chosen scale.

Write \(T=24,\ W=48,\ L=4\) in hours and use rates per hour. Set
\[
 E_z(t)=e^{-zt},\quad F_z(t)=(1-E_z(t))/z,\quad
 B_z(t)=\int_0^t F_z(u)\,du=(t-F_z(t))/z .
\]
For a forcing pulse of length \(T\) followed by \(R\) hours, define
\[
 C_R=\int_R^{R+T} F_\gamma(u)\,du
     =B_\gamma(T)+F_\gamma(T)F_\gamma(R),\qquad
 \rho_R=C_R/B_\gamma(L).
\]
Let \(U=\operatorname{span}(k_0,k_A,k_B)\) and \(\Pi\) project onto its orthogonal complement. Since \(\Pi k_i=0\), the projected visible rate satisfies \(\dot v_\perp=-\gamma v_\perp+\Pi b_{i,d}\) at **every** segment. Integrate the forced scalar equation twice, once for rate and once for level. With \(z_d=B_\gamma(L)\Pi(b_{A,d}-b_{B,d})\),
\[
 \boxed{\Pi D_S=z_d,\qquad \Pi D_H=\rho_R z_d,\qquad
 \Pi D_J=(1+\rho_{52})z_d.}
\]
Writing \(D_\bullet\) also for the gene-by-donor matrices, a common \(\gamma\) therefore obeys
\[
 \operatorname{rank}\,[D_H-\rho_R D_S,\ D_J-(1+\rho_{52})D_S]\le3 .
\]
In particular the second matrix alone needs neither CTRL1 nor CTRL2. The set of columns must share one subspace. Fitting a different subspace to each donor removes the restriction.

**Why the numerical range is sharp for the scalar law.** The derivative \(\partial_\gamma\log F_\gamma(t)=t/(e^{\gamma t}-1)-1/\gamma\) decreases strictly with \(t>0\). The numerator integrates later times than the denominator. Their ratio therefore decreases strictly from \(T(2R+T)/L^2\) to \(T/L\) as \(\gamma\) increases from zero to infinity. Hence \(6<\rho_{52}<192\) and \(6<\rho_{48}<180\). Use a narrower range if a fitted model already restricts the rate. An equivalent test uses \(\Pi D_J=\zeta_R\Pi(D_H-D_S)\), with \(\zeta_R=(1+\rho_{52})/(\rho_R-1)\). At \(R=52\) this slope lies strictly between \(193/191\) and \(7/5\). This form avoids multiplying one noisy library difference by a large number.

## A stronger rank drop that tests the natural mode

Define \(V=\operatorname{span}(k_A,k_B)\), \(\Pi_V\) the projector onto \(V^\perp\), and \(\delta h\) the full rate after the early \(A\) assignment minus the early \(B\) assignment at hour 24. For natural dynamics write \(\Delta F=F_{\kappa_0}-F_\gamma,\ \Delta E=E_{\kappa_0}-E_\gamma\). Set
\[
 X=D_H-\rho_R D_S,\qquad Y=D_J-(1+\rho_{52})D_S .
\]
The early rate difference projected onto \(V^\perp\) is \(F_\gamma(T)\Pi_V(b_A-b_B)\). The natural segment rotates that difference into the visible direction \(k_0\). A late active segment adds its own \(k_A\) or \(k_B\) contribution, which the projection removes. Since \(\Pi_V D_S=B_\gamma(L)\Pi_V(b_A-b_B)\), exact propagation gives
\[
 \begin{aligned}
 \Pi_V X&=\Pi_V k_0\,\Delta F(R)\,u_0^\top\delta h,\\
 \Pi_V Y&=\Pi_V k_0\,[\Delta F(W)+F_\gamma(L)\Delta E(W)]\,u_0^\top\delta h.
 \end{aligned}
\]
Thus with
\[
 \theta_R=\frac{\Delta F(W)+F_\gamma(L)\Delta E(W)}{\Delta F(R)},\qquad
 \phi_R=1+\rho_{52}-\theta_R\rho_R,
\]
the following is a necessary **two-dimensional** restriction,
\[
 \boxed{\operatorname{rank}(D_J-\theta_R D_H-\phi_R D_S)\le2.}
\]
This is stronger than a low-rank interaction alone. Two changing physical clocks constrain both coefficients, and the residual plane must be the same across donors. When \(\kappa_0=\gamma\), both projected residuals vanish and no division is needed. Likewise the second decay is unobservable here if \(k_0\in V\) or every \(u_0^\top\delta h\) vanishes.

For matched collection \(R=52\), the identity
\(\Delta F(W+L)=\Delta F(W)+F_\gamma(L)\Delta E(W)+E_{\kappa_0}(W)\Delta F(L)\)
gives
\[
 \theta_{52}=1-\frac{\int_0^L e^{\kappa_0 t}F_\gamma(t)\,dt}
                       {\int_0^{W+L} e^{\kappa_0 t}F_\gamma(t)\,dt}.
\]
Here \(e^{\kappa_0 t}\Delta F(t)=(\gamma-\kappa_0)\int_0^t e^{\kappa_0 u}F_\gamma(u)\,du\). The displayed coefficient increases strictly with \(\kappa_0\) from \(1-B_\gamma(L)/B_\gamma(W+L)>12/13\) toward 1.

For earlier collection \(R=48\),
\[
 \theta_{48}=1+F_\gamma(L)
 \frac{\int_0^W e^{\kappa_0 t} e^{-\gamma t}\,dt}
      {\int_0^W e^{\kappa_0 t}F_\gamma(t)\,dt}.
\]
The ratio is a weighted mean of the decreasing function \(e^{-\gamma t}/F_\gamma(t)\), so it decreases strictly with \(\kappa_0\). Its supremum is \(F_\gamma(W)/B_\gamma(W)<2/W\) by strict concavity. Hence \(1<\theta_{48}<7/6\). Clock ambiguity crosses the unit coefficient. Never select the collection time from the smaller held error.

### What the original four corners add when fully synchronized

For action \(i\) define \(H=H_i-C,\ S=S_i-C,\ I=J_i-H_i-S_i+C\). Let \(\Pi_i\) project off \(\operatorname{span}(k_0,k_i)\). Then
\[
 \Pi_i I=0,\qquad \Pi_i(H-\rho_{52} S)=0,\qquad
 \Pi_i(J_i-C)=\zeta_{52}\Pi_i(H_i-S_i).
\]
The last test uses disjoint diagonals. The first restriction survives action-specific forcing differences between early and late exposures if the late law is identical after either history. The second and third require the repeated forcing contrast. With a donor-invariant forcing contrast, each donor-centered single effect is already in the same plane. Then a low interaction rank is particularly weak evidence. With donor-varying forcing contrasts the single effects can have full donor rank, while the joint residuals still lie in the plane.

If \(C\) and \(H_i\) share an earlier clock, one disjoint comparison still holds, \(\Pi_i(J_i-S_i)=(\rho_{52}/\rho_R)\Pi_i(H_i-C)\). When the two controls have different clocks the unmatched untreated drift need not lie in either plane. Do not assume a literal low-rank interaction in that case.

### Identifiability and alternatives

If the subspaces are known and \(z_d\) is nonzero for some donor, the projected ratio identifies \(\gamma\) under the maintained assumptions. The second relation then determines \(\kappa_0\) when its denominator and projected signal are nonzero. With unknown planes, report every rate pair compatible with the noise budget. For example, at \(R=52\) the columns of \(D_J-D_H-D_S\) must span a subspace of \(U\). If they already have rank three they identify \(U\) in the ideal model. With \(\gamma\) determined, the rank drop requires all three-by-three minors of \(Y-\theta X\) to vanish at the same \(\theta\). Multiple roots or identically zero minors can leave rates ambiguous. No argument here identifies hidden angles, a unique initial state or individual causal responses.

A weaker model can pass. A common post-exposure drift within a donor cancels from the two-cytokine differences. A scalar temporal filter on donor-specific response amplitudes plus three shared output directions can reproduce the first restriction. A free additive predictor \(D_H+D_S\) already has the correct projected endpoint at matched clocks. Even the second rank drop can be built into a direct regression with two response factors. Test the constrained slopes against unrestricted scalar coefficients, a shared post-exposure drift, additive effects and direct low-rank regression. Separate the ability to reject a restriction from evidence favoring the proposed mechanism.

## A five-donor evaluation that avoids algebraic leakage

Suppose the four measured corners independently add centered errors of equal variance \(\sigma^2\). Even with zero biological effect,
\[
 \operatorname{Var}(H)=\operatorname{Var}(S)=2\sigma^2,\quad
 \operatorname{Cov}(H,S)=\sigma^2,\quad
 \operatorname{Cov}(I,H)=\operatorname{Cov}(I,S)=-2\sigma^2 .
\]
Regressing observed \(I\) on \(H,S\) gives both population slopes \(-2/3\) and \(R^2=2/3\) from noise alone. Leaving donors out reproduces that artifact on the next donor. The shared CTRL1 also induces a positive covariance of the two observed interactions. Averaging factorial main effects over both arms can cancel this covariance under a special equal-variance model, yet reuses all four noises. Use disjoint libraries instead.

1. **Fix the analysis scale.** Use a predetermined common gene list and a per-library transform, with normalization references, screening and weights learned only from permitted training donors. Confirm identical shared-control identities and reconcile any table-specific normalization first. Uniform log offsets from composition can be removed by a fixed common linear centering across genes. A logarithm of relative expression is an explicit observation model. It does not establish absolute population growth.
2. **Hold out one donor with all seven libraries.** Train the physical slopes and the residual subspaces on the other four. For a fixed candidate rate use the leading three left singular vectors of the concatenated training residuals \([X,Y]\), and the leading two of \(Y-\theta X\) inside that common space. Use uncentered matrices. A single four-column training block centered across donors has rank at most three automatically. A candidate that fits large coefficients should be scored with a declared error scale, for example the noise standard deviation of the residual under a fixed variance model. Report sensitivity to equal and unequal arm variances. Hyperparameter selection must stay inside the donor fold. If the training data leave several admissible slopes, carry their spread forward.
3. **Primary endpoint contrast.** Predict the two HIT2 library difference \(D_J\) from \(D_S\) alone for the first test or from \(D_H,D_S\) for the stronger test. Neither input contains any scored library. On the frozen training complement evaluate the error of the constrained prediction. Give every rival the same projected target. Also score full expression by completing the omitted coordinates with a training-only mean or a common predeclared predictor, identically for every arm. Include zero, training mean, \(D_H\), \(D_H+D_S\), diagonal scaling, unrestricted scalar regression and the same-rank direct model. The restricted prediction uses other endpoint measurements of that donor. It is a missing-condition test, separate from open-loop prediction from a measured start.
4. **Protect against noisy predictors.** Let \(h,s,j\) be the three held differences projected off the frozen estimate of \(U\). With the true plane and parameters, independent centered errors across the three library pairs give
\[
 \mathbb E\langle j,h-\rho_R s\rangle=0,\qquad
 \mathbb E\langle h,j-(1+\rho_{52})s\rangle=0 .
\]
Each instrument is measured on libraries disjoint from the entire residual. Show the cross-products \(\langle h,s\rangle,\langle j,s\rangle,\langle h,j\rangle\) before forming any ratio. Tiny or unstable cross-products indicate little identifying signal. Errors in the fitted plane, correlated processing and common batch effects can also move these moments. With only three library pairs there is no fourth independent instrument for the full three-term residual. Its raw projected norm includes measurement noise and subspace estimation error. Use independent technical or biological repeats if available, otherwise report sensitivity rather than a calibrated rejection probability.
5. **Decision.** Report each of the five held errors, signed moments, fitted slopes, discarded energy and changes on deleting a training donor. Compare with the same calculations using unrestricted planes and nuisance-only simulation assumptions fixed before scoring. Extensive unexplained energy outside the trained planes challenges the proposed joint law when it exceeds plausible measurement and fitting effects. A near-zero projected signal on all three pairs is inconclusive. Do not count genes, the two cytokines or overlapping folds as independent replications.

## A separate timing test when the measured dimension is small

For [Ector's delay panel](ector-roles.md), a scalar readout or two measured coordinates can saturate the proposed plane. There is a different exact consequence. Once both schedules are in the same final mode, a single projected level has the form \(c_0+c_1 t+c_2 e^{-\gamma t}+c_3 e^{-\kappa_i t}\) in a common time coordinate. If the final forcing is identical, the linear trend cancels in the early-minus-late contrast. On an equally spaced clock its first differences \(z_n\) must satisfy
\[
 z_{n+2}=(e^{-\gamma\Delta}+e^{-\kappa_i\Delta})z_{n+1}
            -e^{-(\gamma+\kappa_i)\Delta}z_n.
\]
An individual level requires second differences. Subtracting a separate natural trace may add the natural mode \(\kappa_0\). Fit on other lines or recordings and predict held **levels** from earlier observations. Fitting adjacent noisy differences to each other can manufacture autocorrelation.

For the [MCF-7 p53 study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11965341/) the [timing audit](three-leg-scout.md) gives a common first event and several delays with no documented washout. A fixed final mode implies the same two-root test after the last event. On a common post-event interval the pairwise difference of two schedules with identical final forcing can have at most one strict turning point, since its derivative is a sum of two real decaying exponentials. Reproducible repeated turns reject that observation law. Align absolute clocks, compare pre-event placebo contrasts and preserve experimental grouping. This tests time structure in a reporter. It does not turn those traces into a second RNA factorial experiment.
