# Which part of the fixed half return needs a predicted middle?

**Decision.** For a paired two-edge task compare the fixed half return with a direct origin-kernel forecast whose slope is the equal average of the endpoint slope and the product of the two local slopes. It uses the middle measurements in **training only**. The entire remaining difference is one change of weights on a known training residual. A second control integrates the training uncertainty while retaining just the tangent of the last nonlinear correction. It works even when the edges have disjoint support. The proposed controls have no parameters selected from the three recently scored studies. Their motivation is retrospective.

## Which archived comparison is this?

[Trust](../trust.py) builds a pooled linear forecast \(S\), a local kernel forecast \(L\) and an earlier-coordinate forecast \(A\). Its mean is \(S+u(L-S)+v(A-L)\). The archived [I half](../trust_eval.py) uses \((u,v)=(1,1/2)\) on every estimable edge. At the first edge the last two candidates coincide. On an edge with no usable internal split, the fallback is \((1,0)\) even in half mode. Check the recorded fallback flags before applying the identity elsewhere. [Resplits](../resplit.py) use the fixed gains directly.

The half column differs from I's last-step ratio override, from its calibrated local fit and from its reweighted direct fit. In [J](../pooled_eval.py) and [K](../channel_eval.py) the inherited half column is copied from the earlier archives. Their own last-step half overrides retain the learned prefix and use \(v=u/2\). K's direct model learns an origin-only mixture of pooled and local estimates. That architecture has no explicit feature for the product of the two local slopes. The [H identities](../evidence/innovation-identity.md) and [H evaluation](../moment_eval.py) supply the matched local, full and direct comparisons below.

## Closed form on aligned support

Use exactly the same complete, ordered support rows for all three stages. Write \(X,M,Y\) for their centered matrices, \(q\) for a centered query origin and \(C\) for the per-coordinate regularized covariance from [Edge](../uncertain.py). This includes the pooled pseudo-observations and diagonal floor. Products by coordinate-wise coefficients act columnwise. The kernel alone mixes coordinates. Let
\[
 a=C_{MX}/C_{XX},\quad l=C_{YM}/C_{MM},\quad
 d=C_{YX}/C_{XX},\quad g=C_{XM}/C_{MM}.
\]
Let \((A_m,B)\) be the two coefficients from regressing \(Y\) jointly on \(M,X\). Principal submatrix consistency gives
\[
 A_m=l-Bg,\qquad d=A_m a+B,\qquad d-la=B(1-ga).
\]
For fixed \(u=1,\ v=\theta\), put
\[
 A_\theta=l-\theta Bg,\quad
 R_X=M-aX,\quad R_\theta=Y-A_\theta M-\theta BX,\quad
 d_\theta=A_\theta a+\theta B=(1-\theta)la+\theta d .
\]

For training input \(U\) write \(w_U(t,P)\) for the Gaussian-averaged row of squared-exponential similarities times \((K_{UU}+0.5I)^{-1}\), using the training widths for \(U\). Set
\[
 w=w_X(q,0),\quad m=aq+wR_X,\quad
 P=C_{MM}-a C_{XM},\quad z=w_M(m,P).
\]
The stored historical mean equals \(q\), and both its variance and its covariance with the middle are zero. The prepared second edge gives
\[
 F_\theta=A_\theta m+\theta Bq+zR_\theta,\qquad
 D_\theta=d_\theta q+w(Y-d_\theta X).
\]
Since \(Y-d_\theta X=A_\theta R_X+R_\theta\),
\[
 \boxed{F_\theta-D_\theta=(z-w)R_\theta},\qquad
 \boxed{D_\theta-D_1=-(1-\theta)B(1-ga)(q-wX)} .
\]

These are two separate changes. The first box tests moving from origin weights to second-edge weights. The second box measures shrinkage learned entirely from the training triples. The matched comparator is \(D_{1/2}\), with two scalar regressions and one endpoint slope already present in the fitted candidates. Evaluate the endpoint kernel once with residual \(Y-d_{1/2}X\). At inference it never needs a query-specific middle. \(D_1\) is the matched H direct forecast. Without kernels, \(F_{1/2}=D_{1/2}\) exactly. With kernels, equality holds whenever the weight difference annihilates \(R_{1/2}\). Perfect kernel reproduction of \(q\) by \(wX\) also removes the static slope difference.

For a fixed predicted middle the actual contribution of history relative to a **refitted** memoryless edge is
\[
 F_\theta-L=\theta B\,[q-gm-z(X-gM)],\qquad L=F_0 .
\]
This returns the part of the query origin that the predicted current state cannot reconstruct. It may be useful even when the middle is constant. With four support rows \(X=(1,1,-1,-1)^\top,\ M=(1,-1,1,-1)^\top,\ Y=rX\) in one coordinate, the prescribed regularization gives \(a=l=g=0,\ B=d=r/1.01\). Symmetry of the repeated inputs ensures \(wM=0\), and the second kernel annihilates \(X\) at the constant \(m=0\). Thus the full mean is \(dq\), local is zero and half is \(dq/2\). If the held conditional mean is \(dq/2\), half wins against both, although the predicted middle contains no variation across queries.

## What the average explains

For the paired two-step endpoint the same first state enters both experts, so
\[
 F_{1/2}=\tfrac12(L+A)
        =\tfrac12(L+D_1)+\tfrac12(z-w)R_1,
 \qquad A=F_1,\quad R_1=Y-A_mM-BX .
\]
This is an arithmetic identity. The two fitted experts share data, features and errors. Statistical independence is unnecessary. Equal weights minimize expected squared loss along the segment exactly when the two risks agree, apart from identical predictions.

For common scoring rows and weights, let \(r_A,r_L,r_F\) denote the three RMSEs. The squared disagreement is \(2r_A^2+2r_L^2-4r_F^2\), and the normalized error inner product is \((4r_F^2-r_A^2-r_L^2)/(2r_A r_L)\). The [paired I scores](../evidence/inew.csv) give the following descriptive reconstruction. [Holdout panels](../holdout.py), [task construction](../new_studies.py) and [window eligibility](../panels.py) give at least six distinct training people for each paired window, enough for the internal splits. These calculations use only the archived aggregate scores. Individual predictions were not replayed.

| Study | Full H | Local H | I half | RMS disagreement | Error cosine | Half gain over better member |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GSE165149 | 0.205972 | 0.208272 | 0.205403 | 0.053317 | 0.96693 | +0.277% |
| GSE253864 | 0.557970 | 0.558105 | 0.554082 | 0.132648 | 0.97175 | +0.697% |
| GSE56960 | 0.315692 | 0.312822 | 0.313373 | 0.047202 | 0.98876 | −0.176% |

The meal cohort favors local H in raw RMSE. The [K comparisons](../evidence/knew.csv) do not establish whether the improvement over K requires nonlinear middle matching. Marginal scores alone cannot recover the error of \(D_{1/2}\) or of \((L+D_1)/2\).

## Current signal, conditional smoothing and historical gain

For the first step, \(P\) is fixed by support across all queries of a task. On the second step write \(\Lambda=\operatorname{diag}((\mathrm{length2}_M+P)^{-1})\) and \(c_P=\prod_j(1+P_j/\mathrm{length2}_{M,j})^{-1/2}\). The kernel row before the ridge solve has entries
\[
 c_P\exp[-(m-M_i)\Lambda(m-M_i)^\top/2].
\]
At two steps the propagated uncertainty changes the width and amplitude of this row. The kernel matrix inverted on support remains the original one. Endpoint variance never feeds back into the two-step mean. With \(m_0=aq\), compare the four rows \(w_M(m_0,0),w_M(m,0),w_M(m_0,P),w_M(m,P)\), holding the explicit current and historical terms fixed. Subtract the origin row \(w\) first. The four rows then separate linear transport into the second dictionary, the nonlinear first-step mean, uncertainty smoothing and their interaction. Report the cross difference or average each factor's effect over both settings of the other.

A direct compilation supplies an equality check. Use row features \(\xi=[q,w]\) and stack \(T=[\operatorname{diag}(a)\,;\,R_X]\) vertically, so \(m=\xi T\). The second log similarity before solving is
\[
 \log c_P-\tfrac12\xi T\Lambda T^\top\xi^\top+
 \xi T\Lambda M_i^\top-\tfrac12 M_i\Lambda M_i^\top .
\]
All coefficients of this quadratic and of the linear terms can be formed at training. Keep the diagonal-plus-low-rank factors for wide panels. This function of the origin reproduces \(F_\theta\) pointwise. Comparing two implementations of the same function can test numerical consistency. The useful scientific comparisons remove or alter the cross-stage matching rule.

### Why the variance is different

Put \(S_X=C_{XX}-gC_{MX}\) and let \(\nu_A\) be the full linear residual variance. [Fusion](../trust.py) assigns
\[
 \nu_\theta=\nu_A+(1-\theta)^2 B^2 S_X .
\]
For the linear-only propagation \(P_{\rm seq}=A_\theta^2P+\nu_\theta\), while the residual variance for a direct slope \(d_\theta\) is \(P_{\rm dir}=C_{YY}-2d_\theta C_{YX}+d_\theta^2 C_{XX}\). Their difference is
\[
 P_{\rm seq}-P_{\rm dir}=2(1-\theta) B g A_\theta P.
\]
Indeed the last residual after shrinkage has covariance \(-(1-\theta)BgP\) with \(M-aX\). The sequential independent-noise approximation omits that term. It may overstate or understate the error. Equality at \(\theta=1\) recovers the earlier H result.

For the integrated kernel, let \(L(Z),A(Z)\) denote the two point functions at common \(Z\sim N(m,\operatorname{diag}P)\) with history \(q\). Let \(V_L,V_A\) include their own innovation noises. The code's reported marginal variance satisfies, coordinate by coordinate and up to numerical clipping,
\[
 V_\theta=(1-\theta)V_L+\theta V_A-
 \theta(1-\theta)\{\operatorname{Var}[A(Z)-L(Z)]+B^2 S_X\}.
\]
This follows by taking the variance of the weighted function and adding \(\nu_\theta\). The variance is a model estimate. Its calibration is an empirical question. On longer paths this fused variance and the updated history affect future means. Averaging two entire trajectories no longer implements half.

## Locate K's departure from half without retraining

Use each full K seed separately. [Channel features](../channel.py) and [pooled propagation](../pooled.py) set the first-step local weight \(u_1\), with pooled slope \(s_1\). The K and H cuts satisfy
\[
 m_K=s_1q+u_1(m-s_1q),\qquad
 P_K=P+(1-u_1)^2(a-s_1)^2C_{XX},\qquad h_K=h_H=q .
\]
At the K cut \(c_K=(m_K,P_K,q)\), compute the same second-edge pooled, local and full experts \(S_K,L_K,A_K\). Let \(F(c)=(L(c)+A(c))/2\). With K's actual second weights \(u,v\),
\[
 \boxed{K-F(c_H)=(v-u/2)(A_K-L_K)
    +(1-u)[S_K-F(c_K)]+F(c_K)-F(c_H)} .
\]
The first term is already the difference from K's last-step half override. The second is the remaining final pooled shrinkage. The third comes solely from the prefix and equals \(A_{1/2}(m_K-m)+[w_M(m_K,P_K)-z]R_{1/2}\). Apply the two-by-two mean and variance substitutions to this last term only. Recompute from the saved full-seed means and variances with the same support. Average predictions over seeds before scoring. Input-dependent gains mean that the prediction at the averaged cut generally differs from the average of predictions.

For additive prediction differences \(\delta_j\) summing to \(K-F\), the exact contribution to the MSE change is \(\langle K+F-2Y_{\rm held},\delta_j\rangle\). This allocation sums to the observed difference and splits cross terms symmetrically. It is an algebraic attribution on fitted predictors. A learned replacement mechanism still needs a matched retrain.

## Disjoint support and direct controls that preserve training information

[The split](../panels.py) supplies disjoint blocks for \((X,M_L)\) and \((M_R,Y)\). Keep the registered orientations and the actual centering conventions. The query middle is reported using the union mean in [normalization](../fit_spectral.py), while the two training edges center their own inputs and outputs separately. They pass deviations directly. Adding an offset between the two mean conventions changes the fitted rule.

There is no observed \(X,Y\) covariance. [Trust preparation](../trust.py) starts each disconnected pair without history, so the historical slope and extra residual are zero. [I evaluation](../trust_eval.py) emits its named half and direct forecasts only on joined support. Applying fixed \((1,1/2)\) on separated edges reduces exactly to local H. K's history features are disabled on these edges by the support variance mask. K may still adapt the current gain using the predicted mean and variance. A gap between refitted networks there cannot demonstrate the return of earlier information.

Even if the two groups share a population and middle marginal, the two pairwise correlations \(r_{XM},r_{MY}\) permit endpoint correlations
\[
 r_{XM}r_{MY}\ \pm\ \sqrt{(1-r_{XM}^2)(1-r_{MY}^2)}
\]
and every intermediate value. Resolve \(X,Y\) into components parallel and orthogonal to standardized \(M\) and allow their residual correlation to vary. Joint Gaussians attain the full range. The chain slope is the interval center in common units. The unknown partial slope cannot be supplied by arbitrarily matching rows. Different middle populations make even this common-marginal calculation a sensitivity analysis.

### A training-only nonlinear transfer

For the first edge let \(R_X=M_L-aX\). On the second edge write \(f(t)=w_{M_R}(t,P)R\), \(R=Y-lM_R\). A first direct comparator transfers the second fit to all first-edge training destinations. With \(w=w_X(q,0)\), it predicts
\[
 T_{\rm labels}(q)=la q+w\,[lM_L+f(M_L)-laX].
\]
Thus the difference from the local two-step forecast is \(f(m)-w f(M_L)\). Here \(P\) is used at training destinations solely to match the smoothing rule. Evaluating those destinations at zero variance is a distinct measured-support control. There are no fabricated biological pairs.

A stronger direct control exactly preserves any affine part of \(f\). Let \(f_0=f(0)\), let \(J\) be its full row-input Jacobian at zero, and \(e(t)=f(t)-f_0-tJ\). Use
\[
 T_{\rm affine}(q)=lm+f_0+mJ+w e(M_L),
 \qquad F_{\rm local}-T_{\rm affine}=e(m)-w e(M_L).
\]
Because \(m=aq+wR_X\), this is just a fixed intercept, linear origin map and origin kernel applied to training coefficients. It requires no predicted query middle at serving time. To avoid a dense gene-by-gene Jacobian, write \(f(t)=k(t)W\) with \(W=(K_R+0.5I)^{-1}R\). Then \(J=\Lambda M_R^\top\operatorname{diag}(k(0))W\). Retain this factorization. Neither rule tunes a gain. Both can use the existing support and stored origin, without a history label on the second edge.

For paired half replace \(l\) by \(A_{1/2}\) in the outside linear term, add \(Bq/2\), use \(M_L=M_R=M\), and use the residual \(R_{1/2}\) in \(f\). The difference \(e(m)-w e(M)\) isolates how nonlinear evaluation at a new predicted middle differs from transferring the same nonlinear fit on the training destinations. For a pure curvature check, omit \(w e(M)\) and take the tangent at the predicted reference \(m(0)\). This matches the complete prediction and its first derivative at \(q=0\). A trained history coefficient copied from a separate paired study would introduce extra information. Supply it to both methods and score it separately.

There is a label-free magnitude check. In whitened coordinates the Hessian of a unit radial kernel is \((xx^\top-I)\exp(-\|x\|^2/2)\), with operator norm at most one. Taylor's inequality thus gives
\[
 \|e(m)-w e(M_L)\|_2
 \le \tfrac12 c_P\sum_j\|W_j\|_2
 \left(\|m\|_\Lambda^2+\sum_i |w_i|\|M_{L,i}\|_\Lambda^2\right).
\]
Here \(\|t\|_\Lambda^2=t\Lambda t^\top\). The actual difference is cheaper to interpret when this bound is loose. If the right-hand side is tiny, substantial improvement in RMSE from this nonlinear evaluation is impossible by the reverse triangle inequality.

## Minimal replay and decision

1. On each paired two-edge and doubled-stride task check the eligible flags and verify \(2F_{1/2}=L+A\), the direct-plus-weight-change identity, and the compiler equality before reading query targets. Use H's middle for half. The generic I middle saved by the trust evaluator belongs to its calibrated rollout. Check widths separately. A fixed affine decoder preserves mean identities if applied to every prediction with the same offset. Averages of variances do not obey that rule.
2. Seal \(D_1,D_{1/2},(L+D_1)/2,T_{\rm affine}\), the four kernel substitutions and the half forecast with identical input rows and training support. For disconnected support retain the actual first-order forecast, the chain slope, transferred training labels and the affine control. Never use left support endpoints or right support origins from the omitted columns. Use real measured query middles only in a separately labeled restart.
3. For any baseline \(B_0\) and increment \(\Delta\) report \(\|\Delta\|^2\) and \(2\langle Y_{\rm held}-B_0,\Delta\rangle-\|\Delta\|^2\). The latter is the exact MSE saved. Use [score.py](../score.py) weights over coordinates, repeated windows within people, people within groups and then groups. Apply any centering identically before products. Keep raw and centered errors separate and compare within study before aggregation. Do not select a new weight from these outcomes.
4. A win over \(D_1\) alone permits a static shrinkage explanation. A win over \(D_{1/2}\) requires beneficial reweighting of the second residual. To support the more specific role of a nonlinear predicted middle, also require improvement over the affine transfer and the mean-substitution control on unused data. Even then the exact compilation rules out an information gain over unrestricted origin-only prediction. The remaining claim concerns an inductive restriction and reuse at a cut.
