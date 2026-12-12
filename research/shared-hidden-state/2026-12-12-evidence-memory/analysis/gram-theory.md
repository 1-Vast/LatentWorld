# What a rank-one relaxation model can identify across switches

**Claim under review.** Fix all parameters that determine each single-action response, including the signs chosen for its visible direction. A two-segment visible trajectory depends on one additional scalar, the inner product of the two hidden directions. Reversing the order reuses the scalar with a different coefficient. Recovering that scalar empirically requires a nonzero measured coefficient and control of the other parameters. Even continuous single-action measurements from one start can leave the reverse response ambiguous. The proofs and counterexamples below concern the specified deterministic model, with no new biological fit.

## Exact real-time update

Let \(v=P h\in\mathbb R^D\) be the visible rate, \(w\in\mathbb R^m\) its unobserved complement, and \(Y\) the accumulated log displacement. Initialize \((Y,v,w)=(0,f(x_0),0)\) once. Within action \(i\), including natural action \(0\), use
\[
 \dot Y=v,\qquad
 \dot h=-K_i h+(b_i,0),\qquad
 K_i=\gamma I+(\kappa_i-\gamma)u_i u_i^\top,\qquad
 u_i=(k_i,s_i r_i),\quad s_i=\sqrt{1-\|k_i\|^2},\quad\|r_i\|=1 .
\]
Both rates are positive and \(\gamma\) is shared. All coefficients are constant within a segment. There is no hidden reset at a switch. The formulas assume the same visible rate units and hidden coordinates throughout. A log count prediction adds the original log count to \(Y\) once.

For duration \(t\), define
\[
 E_\lambda=e^{-\lambda t},\qquad F_\lambda=(1-E_\lambda)/\lambda,\qquad
 H_\lambda=(t-F_\lambda)/\lambda .
\]
Use \(\Delta E_i=E_{\kappa_i}-E_\gamma\) and the same convention for \(F,H\), always at segment \(i\)'s own duration. Since \(u_i u_i^\top\) is a projector, \(e^{-tK_i}=E_\gamma I+\Delta E_i u_i u_i^\top\). Its first and second integrals replace \(E\) by \(F,H\). Define the visible blocks
\[
 T_i=E_\gamma I_D+\Delta E_i k_i k_i^\top,\quad
 J_i=F_\gamma I_D+\Delta F_i k_i k_i^\top,\quad
 R_i=H_\gamma I_D+\Delta H_i k_i k_i^\top .
\]
The vectors and scalars controlling the switches are
\[
 p_i=s_i\Delta E_i k_i,\quad o_i=s_i\Delta F_i k_i,\quad
 \psi_i(v)=p_i^\top v+o_i^\top b_i,\quad
 \beta_i=s_i^2\Delta E_i,\quad q_i=r_i^\top w .
\]
The exact update uses the incoming \(v,w\) on every right-hand side,
\[
 \begin{aligned}
 v^+ &= T_i v+J_i b_i+p_i q_i,\\
 Y^+ &= Y+J_i v+R_i b_i+o_i q_i,\\
 w^+ &= E_\gamma w+r_i\{\psi_i(v)+\beta_i q_i\}.
 \end{aligned}
\]
The clock factors have different units. \(p_i\) converts rate to rate, \(o_i\) converts rate to displacement, and \(o'_i=p_i\). Zero duration is identity. Splitting one unchanged action anywhere gives exactly its unsplit result. Positive damping contracts rates on each common schedule by at most \(\exp[-\sum_i \min(\gamma,\kappa_i)t_i]\) for a difference in initial rates. The integrated log displacement can still grow linearly under sustained forcing.

## Two segments and a direct prediction with identical information

Write \(Y_i(t;v)=J_i v+R_i b_i,\ v_i=T_i v+J_i b_i\) for a fresh segment with \(w=0\). Put \(v=f(x_0)\), durations \(t,u\), and \(G_{ab}=r_a^\top r_b\). Then
\[
 \begin{aligned}
 \bar Y_{ab}&=Y_a(t;v)+Y_b(u;v)+J_b(u)(v_a-v),\\
 Y_{ab}&=\bar Y_{ab}+o_b(u)\psi_a(t;v)\,G_{ab},\\
 v_{ab}&=T_b v_a+J_b b_b+p_b\psi_a(v)G_{ab}.
 \end{aligned}
\]
The entire extra vector is
\[
 s_a s_b k_b\Delta F_b(u)
 \big[\Delta E_a(t) k_a^\top v+\Delta F_a(t) k_a^\top b_a\big]G_{ab}.
\]
This separates the actual first and second durations. For a fixed ordered pair and start, every residual vector must lie along \(k_b\). Across a grid of durations each projected residual matrix has rank at most one. At short times \(\Delta E_i=(\gamma-\kappa_i)t+O(t^2)\) and \(\Delta F_i=(\gamma-\kappa_i)t^2/2+O(t^3)\). A short second segment can be practically uninformative. Under a long first segment the initial-rate contribution vanishes, while the forcing contribution can persist.

Only the scalar is reciprocal. For \(0\to a\) and \(a\to0\) the baselines, read directions, write amplitudes, start and durations can all differ. With fixed parameters, stack observed residuals \(d_j=C_j(Y^{\rm obs}_{ab}-\bar Y_{ab})\) and sensitivities \(l_j=C_j o_b\psi_a\). Noiseless identification requires \(\sum_j\|l_j\|^2>0\) and exact consistency with one \(G_{ab}\in[-1,1]\). The unconstrained least-squares estimate is \(\sum_j l_j^\top d_j/\sum_j\|l_j\|^2\). Check orthogonal and scale residuals, repeated starts, duration extrapolation and the reversed order before accepting reciprocity. A clipped coefficient can conceal a failed model. Under a fixed Euclidean error radius \(\xi\) for the stacked residuals, scalar error relative to the unconstrained estimate is at most \(\xi/\sqrt{\sum_j\|l_j\|^2}\) when the other quantities are exact.

The displayed prediction is also an exact **direct** formula. It uses the same initial measurement and planned schedule. The term \(J_b(v_a-v)\) captures carryover even when the hidden inner product vanishes. Include this term in the zero-hidden-comparison model. For \(a=b\), retain \(G_{aa}=1\) to preserve the semigroup. Comparing against a simple sum of two fresh displacements would attribute visible-rate carryover to the hidden component.

## What sustained trajectories can actually determine

### Observable factorization without fitting every rate

In a fresh segment \(Y_i\) is independent of \(r_i\). Independent orthogonal transformations of each \(r_i\) preserve all sustained trajectories. A single common orthogonal transformation preserves every mixed trajectory as well. There is also a sign convention for each action. Changing \((k_i,r_i)\) to \((-k_i,-r_i)\) fixes \(K_i\) while reversing all off-diagonal Gram signs incident on \(i\). Fix signs before transferring estimates between fits. Angles interpreted without this convention have no empirical sign.

Assume enough variation in known initial rates to determine \(J_i(t)\) from the slope of \(Y_i(t;v)\), and continuous clocks. Drop the action index. By uninterrupted continuation the observed residual
\[
 D(t,u;v)=Y(t+u;v)-Y(t;v)-Y(u;v)-J(u)(\dot Y(t;v)-v)
         =o(u)\psi(t;v).
\]
Differentiating with respect to the initial rate gives
\[
 J(t+u)-J(t)-J(u)T(t)=o(u)p(t)^\top .
\]
Integrating over the first duration from zero to \(t\), using \(T=J'\) and \(R'=J\), yields
\[
 R(t+u)-R(t)-R(u)-J(u)J(t)=o(u)o(t)^\top .
\]
In particular \(R(2t)-2R(t)-J(t)^2\) must be positive semidefinite of rank at most one. A nonzero diagonal block gives \(o(t)\) up to sign, cross-time blocks fix the remaining relative signs, and the original residual gives \(\psi\) by projection onto \(o(u)\). This constructs the mixed two-segment coefficient up to the sign convention from sufficiently rich sustained data. Comparing this constrained direct fit to an unrestricted projected residual is an independent test of the proposed mechanism. Deriving the quantities from the fitted model itself would check arithmetic only.

### A finite sufficient design

Initial rates need not be measured directly. For one action, assume \(0<c=\|k\|^2<1\), \(\gamma\ne\kappa\), common forcing, and starts with common scheduled measurements at \(0,\Delta,2\Delta,3\Delta\). Use \(D+1\) starts such that the unknown rate differences from a reference form an invertible \(D\times D\) matrix \(V\). Define \(X_i\) as the columns of **displacement** differences from that reference, \(Z_i=X_{i+1}-X_i\), and \(M_i=Z_iZ_0^{-1}\). Then \(X_i=J(i\Delta)V\) and \(Z_0=J(\Delta)V\). With \(e_\lambda=E_\lambda(\Delta)\), \(n=k/\sqrt c\) and integrals evaluated at \(\Delta\),
\[
 M_i=e_\gamma^i(I-W)+e_\kappa^i W,\qquad
 W=w_* nn^\top,\qquad w_*=\frac{cF_\kappa}{(1-c)F_\gamma+cF_\kappa}.
\]
For \(D\ge2\), \(I,M_1\) are independent, so \(M_2=(e_\gamma+e_\kappa)M_1-e_\gamma e_\kappa I\) identifies both roots. Exactly one assignment makes \(W=(M_1-e_\gamma I)/(e_\kappa-e_\gamma)\) rank one with its nonzero eigenvalue in \((0,1)\). Swapping gives the full-rank \(I-W\). Recover the rates by negative log divided by \(\Delta\), and \(c=w_*F_\gamma/[(1-w_*)F_\kappa+w_* F_\gamma]\).

For \(D=1\), add \(4\Delta\) and use the next recurrence for \(M_3\). The scalar determinant \(M_2-M_1^2=w_*(1-w_*)(e_\gamma-e_\kappa)^2\) is positive. This recovers an unordered pair. A unique rate common to several active actions can fix the labeling. Near coincident rates or small amplitudes make the inversion fragile.

Once \(J,R\) are determined, recover the reference rate and forcing from the two observations at \(\Delta,2\Delta\) by solving \(Y(t)=J(t)v+R(t)b\). On each common eigenaxis the ratio \(R(t)/J(t)\) increases strictly. The scalar \(J\) is positive, increasing and strictly concave for \(t>0\), so \(R<tJ\) and \(tJ'<J\), giving \(J^2-RJ'>0\). Then \(V=J(\Delta)^{-1}Z_0\).

**When \(\gamma\) is independently known**, two starts can suffice even for large \(D\). Use one vector difference in each \(Z_i\). If \(d=Z_1-e_\gamma Z_0\ne0\), then \(Z_2-e_\gamma Z_1=e_\kappa d\). Put \(u=d/(e_\kappa-e_\gamma)=F_\kappa kk^\top\Delta v\). The unknown initial-rate difference is \(\Delta v=(Z_0-u)/F_\gamma+u/F_\kappa\), hence \(n=u/\|u\|\) and \(c=\|u\|/(F_\kappa n^\top\Delta v)\). The same two-clock linear system gives the absolute rate and forcing. These are exact sufficient conditions. Biased sampling of later populations, origin-dependent forcing, noisy sparse clocks or a nearly singular design can invalidate them. Estimating the rates of the observed starts does not identify \(f\) on new inputs.

### A continuous calibration curve need not identify the reverse

Take \(D=1,\ m\ge2,\ v=1,\ \gamma=1,\ \kappa=2,\ k=\sqrt c,\ b=1+c\). Then
\[
 v_c(t)=1+\tfrac12 c(1-c)(1-e^{-t})^2 .
\]
All single-action measurements from that start agree under \(c\) and \(1-c\). Fix natural \(c_0=1/2\). Compare two models for action \(a\) with \((c_a,G_{0a})=(1/4,0)\) and \((3/4,2/(7\sqrt3))\). Both Gram choices are feasible. For a natural prefix of length \(\log 2\), \(v_0^{\rm end}-1=1/32\) and \(\psi_0=-7/32\). Changing \(c_a\) changes the visible carryover term by \(\Delta F_a(u)/64\). The second model adds exactly \(-\Delta F_a(u)/64\) through the hidden term. Thus all \(0\to a\) suffix durations agree, including the whole visible trace. In reverse the visible baselines coincide but only the second model has a nonzero hidden term for positive durations. The ambiguity here is in the other fitted parameters despite a nonzero calibration sensitivity. Different prefix durations or additional starts can distinguish the models.

## Joint attainability and sharp bounds

Across actions, a proposed matrix is realizable exactly when
\[
 G=G^\top\succeq0,\qquad G_{ii}=1,\qquad \operatorname{rank}G\le m .
\]
Necessity follows from inner products. Factoring a feasible matrix supplies actual unit vectors, with zero padding as needed. With several measurements impose every constraint on **one** such matrix. The Gram entries are identifiable only to the extent that the measured residuals constrain them. A singular-value or dimension cap is an additional modeling assumption.

Suppose the only fixed off-diagonal entries are \(\alpha_i=G_{0i}\). Decompose \(r_i=\alpha_i r_0+\rho_i z_i\), with \(\rho_i=\sqrt{1-\alpha_i^2}\) and \(z_i\) unit and orthogonal to \(r_0\) whenever \(\rho_i>0\). Hence
\[
 G_{ij}=\alpha_i\alpha_j+\rho_i\rho_j H_{ij},\qquad
 H\succeq0,\quad \operatorname{diag}H=1,\quad\operatorname{rank}H\le m-1 .
\]
Rows with zero residual length can be omitted. With \(m\ge3\) each missing pair fills exactly \([\alpha_i\alpha_j-\rho_i\rho_j,\alpha_i\alpha_j+\rho_i\rho_j]\). For \(m=2\) only the two endpoints are available with mutually consistent residual signs. For \(m=1\) all anchors must be signs and determine the pairs. For any scalar readout multiply the interval by its signed sensitivity and sort. A vector endpoint ranges over a line segment for \(m\ge3\), so independently taking each coordinate's upper endpoint can be impossible. Three unanchored residual vectors cannot all have pairwise dot product \(-1\).

For additional known pairs or interval constraints on their calibrated values, optimize a linear two-segment readout over the common positive semidefinite completion set. This is a semidefinite program if the rank constraint is absent or redundant. Its extrema certify attainable values at fixed \(m\) only if suitable rank witnesses exist. Pairwise intervals alone lose joint restrictions. For two readouts \(c_i+d_i G_{ab}\) of the same unknown pair, the half-width of their difference is \(|d_1-d_2|\rho_a\rho_b\), which may vanish even when both individual intervals are broad. Errors in the frozen rates, baselines or learned readouts need separate propagation. A set for \(G\) alone has no sampling coverage guarantee.

## Three segments

For \(a,b,c\) let \(E_b=E_\gamma(t_b)\), \(\psi_a=\psi_a(v)\), \(\bar v_{ab}=T_bv_a+J_b b_b\) and \(\bar Y_{abc}=\bar Y_{ab}+J_c\bar v_{ab}+R_c b_c\). The hidden state at the second cut is
\[
 w_{ab}=E_b r_a\psi_a+r_b[\psi_b(v_a)+\beta_b\psi_a G_{ab}].
\]
Consequently,
\[
 \begin{aligned}
 Y_{abc}=\bar Y_{abc}
 &+(o_b+J_c p_b)\psi_a G_{ab}\\
 &+o_c[\psi_b(v_a) G_{bc}+ E_b\psi_a G_{ac}
                  +\beta_b\psi_a G_{ab}G_{bc}].
 \end{aligned}
\]
The product is a concrete test of composition. Refitting an unconstrained product coefficient tests the imposed relationship. Formula checks include empty segments, unchanged consecutive actions, and direct projection against the three matrix exponentials.

**A calibrated natural interval.** In \(a\to0\to b\) only the term \(o_b E_\gamma(t_0)\psi_a G_{ab}\) remains uncertain if both anchor entries and the other parameters are known. For a fixed row \(d^\top\) and fixed flanking durations, the width is exactly
\[
 2|d^\top o_b\,\psi_a|\rho_a\rho_b e^{-\gamma t_0}
\]
when both pair extremes are attainable. The baseline and known terms also change with \(t_0\). Test the exponential law on the residual after subtraction. The spread across raw measured endpoints is a different quantity. For \(a\to b\to a\), replace \(G_{ac}\) by 1 and \(G_{ab},G_{bc}\) by the same number. Optimize the resulting scalar quadratic at the endpoints and any feasible stationary point, or enumerate the allowed signs in residual dimension one.

**Three distinct non-anchor labels, with no other constraints.** Project the vector formula onto a scalar row. It has the form \(c_*+A G_{ab}+B G_{bc}+C G_{ac}+D_*G_{ab}G_{bc}\). Apply the anchor decomposition to obtain
\[
 c'+A'x+B'y+C'z+D'xy,\qquad x=H_{ab},\quad y=H_{bc},\quad z=H_{ac}.
\]
For fixed \(x,y\), the extreme \(z\)'s are \(xy\pm\sqrt{(1-x^2)(1-y^2)}\), by decomposing the first and last vectors about the middle one. Both are attainable in a residual plane. Maximizing over \(z,y\) first gives the exact maximum for \(m\ge3\),
\[
 c'+\max_{-1\le x\le1}\big[
 A'x+\sqrt{\{B'+(C'+D')x\}^2+C'^2(1-x^2)}
 \big].
\]
For the minimum take the negative square root and minimize. The inner step maximizes a linear function of \((y,\sqrt{1-y^2})\) on the upper semicircle with nonnegative second coefficient. In one residual dimension enumerate \(x,y=\pm1,\ z=xy\). The one-variable formula does not allow different completions for different outputs in a joint claim.

### Even all two-segment curves can miss the third

Let \(D=1,m=2,\ r_a\perp r_b,\ b_i=0,\ v=1\). In the first model all actions have \(\gamma=1,\ \kappa_i=2,\ k_i=s_i=1/\sqrt2\). In the second take \(\gamma=2,\ \kappa_i=1,\ k_i=-1/\sqrt2,\ s_i=1/\sqrt2\) with the same \(r_i\). The active block in coordinates \((v,r_i^\top w)\) is identical,
\[
 \begin{pmatrix}3/2&1/2\\1/2&3/2\end{pmatrix}.
\]
Only the decay orthogonal to that block differs. Every single and two-segment visible trajectory agrees for every start and duration. In \(a\to b\to a\) the old \(r_a\) component survives the middle step at a different rate, giving second minus first
\[
 o_a(t_3)\psi_a(t_1;1)(e^{-2t_2}-e^{-t_2})\ne0
\]
for positive durations. Known \(\gamma\), a justified ordering of \(\kappa_i\) relative to \(\gamma\), or sufficiently excited visible transverse directions can remove this particular ambiguity. The example satisfies the same Gram matrix throughout.

## What would count as evidence

* **Exact controls.** The [two-segment compiler and interval routines](../gram_state.py) use scalar functions named E, J and L in [the study plan](../GRAM.md), corresponding here to \(E,F,H\). The visible update's returned slope for the second step is \(o_b\). The compiler and recurrent expressions have identical outputs and derivatives when parameters, masks and losses coincide. At three steps the polynomial expression above is an equally direct control. For any length one can carry scalars \(q_j=r_j^\top w\) for all candidate labels, with update \(q_j^+=E_\gamma q_j+G_{ji}(\psi_i+\beta_i q_i)\). This representation uses no explicit private orientation. A deterministic predicted middle adds no measured information beyond the input and schedule.
* **Interval check.** For the one-variable three-label bound let the radicand be \(Q(x)\). Evaluate the endpoints, any zeros of \(Q\) and interior roots of \(4(A')^2Q-(Q')^2=0\), checking the original unsquared values. The branches are linear on pieces in the degenerate identity case. With \(t=\sqrt{1-x^2}\), \(w=B'+(C'+D')x\), a maximizing witness has \((y,r)=(w,C't)/\sqrt{Q(x)}\), \(z=xy+tr\). Negate both entries for the lower branch. If the denominator vanishes use any unit \((y,r)\). Lifting those witnesses through the anchor decomposition verifies a single jointly feasible triple.
* **Structural failures.** The hidden coupling vanishes when \(k_i=0,\ s_i=0,\ \kappa_i=\gamma\), or the relevant duration is zero. Even an active action may have \(\psi_i(v)=0\) by cancellation or \(C o_i=0\) under the chosen observation. Small coefficients make a fitted angle weakly determined. In a multistep path a visibly inactive intervening segment can still attenuate old hidden memory. Arbitrary drive terms in private coordinates, a rate reset, changing \(r_i\) with dose or background, or a nonlinear readout all require rederivation.
* **Actual design limits.** In [the fit](../gram_fit.py) the first coordinate of \(k_i\) is positive. The third-segment example respects that convention by flipping both \(k_i,r_i\) in the second model, leaving every \(K_i\) unchanged. The explicit rollout sets distinct residual directions orthogonal. That completion gives each missing pair its midpoint but is only one choice. The fit allows context and dose effects in \(b_i\). The finite-clock identification argument requires holding these fixed across the starts used to infer the shared slope. Separate assay fits and transfer of a signed anchor between backgrounds add a transport assumption. Report disagreement between supported orderings, calibration sensitivity, start variation and actual measured errors. A one-way holdout cannot establish universal reciprocity or validate unseen non-anchor switches.
* **Direct learning competitors.** Test a source-free clock and action model, the visible carryover formula, a per-ordered-pair fit where both directions are available, an untied duration interaction and a direct schedule predictor with matched supervision. For a wholly held direction compare only models that never fit those outcomes. Enforce shared weights across repeated origins and clocks in the constrained estimate. Quantify movement and held error separately. The potentially useful restriction is a common calibration law across schedules. No identification of molecular axes, individual cell histories or causal treatment effects follows from reproducing a population curve.

This derivation specializes standard tools. The finite-clock argument uses the two-exponential recurrence in the spirit of [Potts and Tasche, §2 on Prony's method](https://www-user.tu-chemnitz.de/~potts/paper/prony.pdf#page=2). The dimension qualification is the Gram-completion constraint studied by [Laurent and Varvitsiotis, Definition 1](https://ir.cwi.nl/pub/19999/19999B.pdf#page=2). For related switched-system identification and the local novelty boundary see the [adjacent literature audit](gram-prior.md). The examples establish mathematical possibilities under the stated equations. They carry no claim of empirical success.
