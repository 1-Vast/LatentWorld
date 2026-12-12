# What two-step history changes in H

This is a post-score algebraic audit of [H](uncertain-card.md). It applies to two adjacent edges using the same complete, aligned support rows. All symbols represent deviations from the corresponding support-stage means. The predictor called **direct** below uses H's own covariance prior, length scales and kernel penalty. A differently tuned endpoint regressor answers a separate question.

## The linear forecast collapses to direct regression

Write \(X,M,Y\) for centered support matrices at the origin, middle and endpoint, and \(q\) for a query origin. Work one coordinate at a time except for the kernel, which uses the whole input vector. The same empirical moments, 12 pooled pseudo-observations and diagonal stabilization make each two-variable covariance a principal submatrix of one regularized covariance \(C\) in order \(X,M,Y\). Define

\[
a_1=C_{MX}/C_{XX},\quad d=C_{YX}/C_{XX},\quad
P_1=C_{MM}-a_1 C_{MX},\quad P_D=C_{YY}-d C_{YX}.
\]

For the second edge let \(a_2,b_2\) be the regression coefficients for \(M,X\), respectively, with residual variance \(\nu_2=C_{YY}-a_2 C_{MY}-b_2 C_{XY}\). The two normal equations give

\[
a_2a_1+b_2=d,\qquad a_2^2P_1+\nu_2=P_D.
\]

Thus the blind linear sequence and the linear endpoint regressor coincide in both mean and marginal variance. The point-evaluated kernel variant also reports \(P_D\) because it drops the uncertainty of the nonlinear correction. The integrated kernel can change that variance.

## Exact nonlinear difference

Define the three support residuals

\[
R_1=M-a_1X,\quad R_2=Y-a_2M-b_2X,\quad R_D=Y-dX=a_2R_1+R_2.
\]

All products with regression coefficients act columnwise. For a support matrix \(S\), write

\[
w_S(v,P)=\mathbb E_{Z\sim N(v,\operatorname{diag}P)}
[k_S(Z,S)](K_{SS}+0.5I)^{-1}.
\]

Here \(k_S\) is H's squared-exponential kernel with scales estimated only from \(S\). The first edge and direct edge therefore have identical row weights \(w_1=w_X(q,0)\). Set \(V_1=a_1q+w_1R_1\), \(w_2=w_M(V_1,P_1)\). Then

\[
H=a_2V_1+b_2q+w_2R_2,\qquad D=dq+w_1R_D,\qquad
\boxed{H-D=(w_2-w_1)R_2}.
\]

The first-edge residual contribution cancels. Any two-step difference from direct regression is entirely a change in the weights on the second-edge residuals. Replacing \(w_2\) by \(w_M(V_1,0)\) isolates the point comparison. Blind predictions contain only query information already present at the origin, even if the effective predictor benefits from this change of weights.

## Which comparison isolates the earlier coordinate?

Let \(a_0=C_{YM}/C_{MM}\) describe the refit using the current coordinate alone, and let \(\gamma=C_{XM}/C_{MM}\). For a current mean \(v\), marginal variance \(P\), and supplied history \(h\), use the same weights \(w=w_M(v,P)\) throughout. The identity \(a_0=a_2+b_2\gamma\) gives

\[
H(v,P,h)-H_0(v,P)=b_2\{h-[\gamma v+w(X-\gamma M)]\}.
\]

The bracketed term predicts history from the current input with H's matched rule. Only the unexplained part of history changes the forecast. With \(h=q\), the blind comparison uses \((V_1,P_1)\) and the measured comparison uses the actual centered middle observation and zero variance. These are the saved memory versus memoryless and refresh versus reset contrasts. Clearing or swapping history under frozen coefficients does not refit the model. Those perturbations measure dependence on the supplied value. The running mean and single lag agree here, so this audit cannot distinguish longer memory, unmatched support or a causal mechanism.

## Replay and descriptive ceiling

[The verifier](../verify_innovation.py) checks hashes for each paired H archive and corresponding G schedule, loads the panel and fixed projection through the data accessor, and rederives the forecast in NumPy float64. It solves for query weights, checks both stored states and separately evaluates the integrated kernel variance using a factored product of Gaussian kernels. The scope is the two source studies on development and test splits and seven previously examined transfer studies, each in native and fixed eight-dimensional coordinates. The 51-gene decoder, disconnected support and incoming study panels are outside this audit.

The [aggregate receipt](innovation_verified.json) records maximum absolute discrepancies and descriptive comparisons. For a baseline \(B\), the update \(U\) is H minus \(B\) in blind tests or refresh minus reset in the measured test. A single retrospective coefficient for all coordinates and rows of a study is

\[
\alpha_*=\operatorname{clip}_{[0,1]}
\frac{\langle Y_{\rm query}-B,U\rangle}{\langle U,U\rangle}.
\]

Use zero for a zero denominator. The inner product averages coordinates, windows within each unit, units within each group, then groups equally. For pooled diagnostics divide each study's three error moments by its own baseline MSE, then average studies within family and families equally. The joint width diagnostic also gives each width equal weight. These percentages transform pooled normalized MSE to RMSE after aggregation and can differ from averages of study-level percentage gains. The oracle uses scored outcomes. It bounds improvements only along the specified line segment on these rows and is ineligible for deployment or prospective comparisons.
