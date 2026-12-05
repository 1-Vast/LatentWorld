# Independent review of two-step decisions under a shared compatible transition

December 1, 2026. In an exact training example with nine schedules, \((0,0)\) uniquely minimizes worst-case regret at \(1/4\). All eight alternatives have unbounded worst-case regret. The rational arithmetic entry point proved 17 of 36 pairs had a strict ordering. Comparing individual endpoint ranges proved 12. The remaining 19 pairs comprise 16 genuine reversals and three exact ties. Allowing an unmeasured natural intercept changes the main positive margin to an unrestricted interval. The independent replay used exact fractions and the scalar quadratic vertex formula. [Complete pair, action-choice and witness record](identified_replay.json)

The claim covers two fixed action sequences, a common initial state, a fixed scalar linear utility and a single unknown coefficient vector shared by both steps and both sequences. The model is affine in state given each action. Fixed nonlinear input descriptors can be incorporated before the transition. Nonlinear state features evaluated again at the predicted state, a state-dependent feedback policy, or a quadratic terminal utility generally change the polynomial degree.

## Derivation and observation model

Write each state in augmented coordinates \(y=(1,x^\top)^\top\). At step \(h\) of schedule \(s\), the augmented transition is \(T_{s,h}(v)=T^0_{s,h}+\sum_i v_i T^i_{s,h}\). The first row of \(T^0\) propagates the constant and the first rows of all \(T^i\) vanish. This representation also covers a predeclared coefficient sharing scheme or a data-compatible affine family. Action descriptors can differ across steps while \(v\) is common. For augmented linear readout \(r\), initial state \(y\) and \(U_s=r^\top T_{s,2}(v)T_{s,1}(v)y\), define

\[
\begin{aligned}
c_s &= r^\top T^0_{s,2}T^0_{s,1}y,\\
\ell_{s,i} &= r^\top(T^i_{s,2}T^0_{s,1}+T^0_{s,2}T^i_{s,1})y,\\
Q_{s,ij} &= \tfrac12r^\top(T^i_{s,2}T^j_{s,1}+T^j_{s,2}T^i_{s,1})y.
\end{aligned}
\]

Subtract the three coefficient arrays for schedules A and B to obtain their common-model decision margin \(D(v)=c+\ell^\top v+v^\top Qv\). A positive lower bound establishes strict dominance. Bounds equal to zero justify only weak dominance unless another argument excludes equality. Finite or identified scalar comparisons can coexist with unidentified individual endpoints.

For exact constraints \(X\theta=y\), the entire compatible affine family is \(\theta_c+Nv\) with \(XN=0\) and unrestricted \(v\). For the whole free space, the infimum is finite exactly when \(Q\succeq0\) and \(\ell\in\operatorname{im}Q\). Its attained value is \(c-\ell^\top Q^+\ell/4\). Apply the same criterion to \(-D\) for the supremum. The two sides can have different finiteness. A compact supplied ellipsoid can be pulled back to \(\|v\|\le R\) using its validated factorization. A residual ball around a rank-deficient training design yields a cylinder. With additional independently imposed bounds on free directions, the intersection can be a product of balls. Using one trust region then requires proving the precise feasible set equivalence or declaring an approximation. A Frobenius bound on an entire coefficient family is an extra modeling choice unless justified by the observation design, regularization assumption or calibration.

The ball minimizer satisfies \((Q+\lambda I)v=-\ell/2\), \(Q+\lambda I\succeq0\), \(\lambda\ge0\), \(\lambda(\|v\|^2-R^2)=0\). The leftmost eigenspace may require a boundary component in the hard case. A numerical feasible point supplies an upper bound on the minimum. A positive sound lower certificate can use a positive-semidefinite augmented matrix for \(D(v)-m+\lambda(\|v\|^2-R^2)\) with exact original coefficients. The global optimality conditions and the hard case are established trust-region results. [Adachi et al., Theorem 1.1](https://doi.org/10.1137/16M1058200)

## Independently chosen counterexample

Take \(x'=ax+bu+cux\) with two exact training observations, \(f(0,1)=-1\) and \(f(1,1)=-1\). They imply \(b=-1,c=-a\). Choose \(x_0=1\). The zero-action schedule \(A=(0,0)\) ends at \(a^2\). Schedule \(B=(1,1/2)\) ends at \(-(a+1)/2\). Neither endpoint has a unique value. Their difference is

\[
D(a)=a^2+\tfrac12a+\tfrac12=(a+\tfrac14)^2+\tfrac7{16}.
\]

This proves a strict order for every real \(a\), independent of a parameter cap. The nominal gradient at \(a=0\) is \(1/2\) along the unobserved parameter direction. A query test requiring exact point identification would abstain. Even if every parameter is restricted to \([-2,2]\), subtracting separate endpoint intervals gives \([-1/2,11/2]\), and allowing the operator to change between steps gives \([-9/2,11/2]\). The sharp common-parameter interval is \([7/16,11/2]\). An independent reversing case uses \(B'=(1,0)\), giving \(D'(a)=a^2+a\). Choosing \(a=-1/2\) or \(a=1\) reverses the preferred schedule. Both coefficients reproduce all observations.

For all schedules \((u,v)\) using inputs \(0,1/2,1\), direct composition gives \(x_2=(1-v)(1-u)a^2-(1-v)ua-v\). The independent replay derived each of the 36 pairwise differences with rational arithmetic and compared the entire compatible range against the result obtained by starting from training rows in `IdentifiedTwoStep`. With a free natural intercept \(h\), the admissible law becomes \(f(x,u)=(1-u)(ax+h)-u\). The main difference gains \(h(a+1/2)\). Even setting \(a=0\), choices \(h=-3\) and \(h=1\) give the same two training endpoints and differences \(-1\) and \(+1\). A new observation \(f(0,0)=0\) forces \(h=0\) and restores the original range, whereas repeating \(f(0,1)=-1\) leaves the range unbounded on both sides. [Independent exact deployment replay](replay_identified.py)

For the stated maximization utility, the loss from committing to schedule \(s\) is \(\max_r U_r(a)-U_s(a)\) in one compatible world \(a\). For the finite action list, taking the worst \(a\) and rival \(r\) gives \(\max_r\sup_a[U_r(a)-U_s(a)]\). Every rival to \((0,0)\) has leading coefficient \((1-u)(1-v)<1\). The relative advantage of \((0,0)\) grows without bound as \(a\) tends to \(+\infty\), giving each of the other eight candidates unbounded worst-case regret. For \((0,0)\), the largest of the nine quadratic suprema is \(1/4\), attained by rival \((1,0)\) at \(a=-1/2\). The two terminal utilities are \(1/4\) and \(1/2\). Individual endpoint ranges yield an infinite upper bound for every candidate. The independent vertex calculation and the deployment procedure agreed on all nine regret values, separate bounds and lists of worst rivals. These results depend on the zero-natural-intercept model and its unbounded parameter family. [Nine-schedule regret replay](identified_replay.json)

## Sensitivity to two bounded response errors

Keep both training inputs exact and allow their observed output \(-1\) to have errors \(e_0,e_1\in[-\varepsilon,\varepsilon]\). Write \(y_i=e_i-1\). For the main comparison \((0,0)\) versus \((1,1/2)\), the first endpoint is \(a^2\), and the second is \(((a+y_1-y_0)y_1+y_0)/2\). Completing the square in \(a\) gives its minimizing value \(a=y_1/4\). The difference there is \((7+10e_1-16e_0+8e_0e_1-9e_1^2)/16\). It is affine in \(e_0\) and concave in \(e_1\), so an error-box corner attains the global minimum.

| \((e_0,e_1)/\varepsilon\) | Sixteen times the corner minimum over \(a\) |
|---|---|
| \((-1,-1)\) | \(7+6\varepsilon-\varepsilon^2\) |
| \((-1,+1)\) | \(7+26\varepsilon-17\varepsilon^2\) |
| \((+1,-1)\) | \(7-26\varepsilon-17\varepsilon^2\) |
| \((+1,+1)\) | \(7-6\varepsilon-\varepsilon^2\) |

At \((+\varepsilon,-\varepsilon)\), coefficients \(a=-(1+\varepsilon)/4,\ b=-1+\varepsilon,\ c=(1-7\varepsilon)/4\) reproduce both perturbed training observations and attain the bound. The sharp sign threshold is \((12\sqrt2-13)/17\approx0.2335625\). Below it the preference is strict. At equality a compatible system ties the schedules. Above it compatible systems give both signs, since the zero-error system remains admissible. This result applies to this comparison with fixed states, action values, readout and error-box definition. [Independent corner and attainment record](identified_replay.json)

## Independent replay and defects

The independent two-dimensional oracle replaces the boundary circle by the rational parameterization \(((1-t^2)/(1+t^2),2t/(1+t^2))\), then solves for the real roots of the derivative and includes the omitted point \((-1,0)\). It separately checks interior stationary points. This avoids using the candidate's eigenvalue/secular solver for its reference values. Symbolic matrix multiplication generated 12 vector-valued controlled systems with two shared uncertain coefficients. A grid of 48,040 feasible parameter vectors per case provided a lower-resolution cross-check. An additional 32 generic quadratics and a hard case brought the disk comparison total to 45. Exact symbolic one-sided, flat, indefinite and null-linear examples were checked independently.

On candidate `ad29545d…`, 1,296 expanded single-schedule and common-margin values agreed with direct open-loop multiplication to \(1.71\times10^{-13}\). The 45 disk extrema agreed to \(5.69\times10^{-14}\). The exact schedule, its reversing counterpart and five unrestricted classification examples passed. These are finite implementation checks. Rate or uncertainty coverage in real data was outside this audit. [Raw checks](first_candidate_audit.json) · [Reference fixtures](independent_h2.json) · [Candidate replay](replay_candidate.py) · [Independent oracle](independent_h2.py)

Two independent numerical counterexamples materially changed the review.

1. An earlier solver zeroed eigenvalues according to the largest eigenvalue's scale. For \(Q=\operatorname{diag}(1,10^{16}),\ell=(1,0)\), \(c=0.15,R=1\), it returned a positive minimum of approximately \(0.15\) at \((-1,0)\). The directly feasible \((-1/2,0)\) has value \(-0.1\). The reviewed `ad29545d…` revision passes this example and its sign-flipped maximum by retaining the small positive eigenvalue.
2. For \(f(x,u)=b+4x+u(d+x)\), choose \(b=4503599627370202,\ d=1501199875790067,\ x_0=0\), actions \((1,0)\) versus \((0,1)\). All source coefficients are binary64-exact integers. The true utility difference \(3d-b=-1\) rounded to \(+4\) when computed by subtracting separately expanded large endpoint constants. Exact positivity verification on this rounded polynomial returned `True` for margin \(+1\). Starting independently from four exact training rows, the rational deployment entry point returned \([-1,-1]\). The supported endpoint uses exact source observations, action schedules and readout coefficients. The floating implementation supplies diagnostics. [Side-by-side inputs and outputs](identified_replay.json)

## Closest original sources

| Work and passage inspected | Relevant established result | Remaining project-specific question |
|---|---|---|
| Petrik, Ghavamzadeh and Chow. *Safe Policy Improvement by Minimizing Robust Baseline Regret*, NeurIPS 2016, §3, Definition 2, Eq. 2 and paragraph following Eq. 2 | The same uncertain transition kernel evaluates the candidate and reference policies. The paper explicitly contrasts this objective with bounding the two policy returns separately. Hardness in the general MDP motivates approximations. | An exact two-step solver for the restricted deterministic parametric family, under training-derived parameter geometry. |
| Rigter, Lacerda and Hawes. *Minimax Regret Optimisation for Robust Planning in Uncertain Markov Decision Processes*, AAAI 2021, Definition 2, Eq. 1 and §4 | Comparing a policy to the optimum in the same uncertain system, followed by worst-case model selection, is an established planning criterion. The authors distinguish independent and coupled model uncertainty. | The present finite list and two-step deterministic affine dynamics admit continuous-parameter, exact rational quadratic extrema. |
| Boutilier, Patrascu, Poupart and Schuurmans. *Constraint-based optimization and utility elicitation using the minimax decision criterion*, Artificial Intelligence 2006, §3 | Established connections between pairwise regret, maximum regret and selection of a single action over feasible sets of utility parameters. The authors also use regret to guide additional information acquisition. | Here the uncertainty comes from transition observations with a fixed readout rather than elicited utility parameters. |
| Greco, Mousseau and Słowiński. *Ordinal regression revisited*, EJOR 2008, author summary and model definition | Necessary preference requires one alternative to rank at least as high for every compatible value function. | Here utility is fixed and compatible controlled dynamics generate the outcome. |
| van Waarde, Eising, Trentelman and Camlibel. *Data informativity: A new perspective on data-driven analysis and control*, §III, Definition 1 | A target property may hold for all systems explaining the collected data despite incomplete system identification. | Casting this particular action contrast in degrees one and two allows an explicit witness or one-sided rank. |
| Adachi, Iwata, Nakatsukasa and Takeda. *Solving the Trust-Region Subproblem by a Generalized Eigenvalue Problem*, SIAM 2017, §1, Thm. 1.1, §4 | Exact global optimality conditions and ellipsoidal indefinite trust-region solvers, with an explicit hard case. | Checking structural degree and preserving one physical parameter across the full comparison. |
| Lu and Cannon. *Robust Adaptive Tube Model Predictive Control*, ACC 2019, institutional abstract and problem definition | Set-membership estimation updates uncertain system parameters for robust finite-horizon control. | Feasibility tubes or individual value bounds are different queries from a sharp prescribed pairwise comparison. |

Original records and text [Petrik et al.](https://papers.nips.cc/paper/6577-safe-policy-improvement-by-minimizing-robust-baseline-regret.pdf) · [Rigter et al.](https://arxiv.org/abs/2012.04626) · [Boutilier et al.](https://doi.org/10.1016/j.artint.2006.02.003) · [Greco et al.](https://doi.org/10.1016/j.ejor.2007.08.013) · [van Waarde et al.](https://arxiv.org/abs/1908.00468) · [Adachi et al.](https://doi.org/10.1137/16M1058200) · [Lu and Cannon](https://ora.ox.ac.uk/objects/uuid%3Af2458641-a3c3-40df-9c1c-baf971953f68)

The targeted December 1 search covered shared-model robust baseline regret, necessary preference over compatible utilities, set-membership/data informativity, structured-parameter robust MPC, uncertain repeated parameters in reachability and the ellipsoidal trust-region hard case. The closest direct comparison is Equation 2 of Petrik et al. The result combines established decision semantics and optimization machinery. The coverage leaves open whether an earlier control paper already reported the identical restricted \(H=2\) reduction. A novel general optimizer, preference criterion or class of cellular mechanisms is unsupported by this audit.

## A falsifiable follow-on

For two compatible parameters that predict opposite rankings, score each permissible new experimental design row by whether the two witnesses yield measurably different observations. An experiment that predicts exactly the same observation under both cannot remove this witness pair. After collecting a specified, noisy or noiseless measurement, rebuild the full compatible set and recompute both extrema. Removing one witness pair need not remove all rank reversals. Compare this query-specific choice with a random row and a design chosen to maximize total parameter volume reduction. The preregistered endpoint is the fraction of formerly ambiguous *held-out action comparisons* whose correct sign becomes certified at the same measurement budget. Regret-guided information acquisition has established precedents in utility elicitation. The narrower biological action-contrast experiment-design procedure would need its own prior audit.
