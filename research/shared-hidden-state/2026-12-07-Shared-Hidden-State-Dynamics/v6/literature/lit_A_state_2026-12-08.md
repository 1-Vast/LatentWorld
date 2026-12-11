# Priority check — latent-state sufficiency & identifiability criteria (2025–2026)

Scope: literature only. No data read, no fitting, no remote host, no GPU. Written by the
`lit-state` delegate, 2026-12-08, for the population-level scRNA world model question
(460 edges / 657 populations / 158 strict windows = 82 train + 76 held-out / 2 048 genes;
sci-Plex3 as the second panel).

Method and its limit: every item below was found and read through `web_search`, i.e. through the
**search-index rendering** of the page (abstract, and sometimes body sections). I did not open any
PDF end to end. A sentence is quoted only where the rendering showed it; anything I reasoned rather
than read is marked **(my inference)**. Venue status is quoted as the page stated it — four of the
eight are arXiv preprints whose acceptance I could not confirm, and they are labelled as such
rather than given a conference.

## 1. On the Identifiability of Controlled World Models — UNVERIFIED venue (arXiv:2607.22430v2, 2026-07)

- Xiangteng Zhang, Yang Guan, Bo Zhang, Hongyang Li, Ya-Qin Zhang, Shengbo Eben Li.
  [arXiv abs](https://arxiv.org/abs/2607.22430) · [HTML v2](https://arxiv.org/html/2607.22430v2)
- Read: abstract and the identifiability-condition section of v2 (three index renderings).
- Quote: "a joint identifiability condition for controlled world models with Gaussian latent states,
  which consists of two coupled components: (1) representation identifiability and (2) transition
  identifiability. The former depends on the spectral separation property while the latter is related
  to non-degenerate variation of conditional action." … "minimizing the LeJEPA-style predictive
  objective can recover both latent states and controlled dynamics in the sense of orthogonal
  transformation." … "transition prediction error is upper-bounded inverse to the spectral separation
  margin" and counterfactual error amplifies inverse to the weakest excitation margin (four nonlinear
  observation settings).
- Why it is the closest thing to the judge this project lacks: it separates *state* recoverability
  from *transition* recoverability, and both come with a **quantitative margin** rather than a yes/no.

## 2. Your Probabilistic JEPA Is Secretly a Hidden Markov Model — UNVERIFIED venue (arXiv:2608.13621v1, 2026-08)

- Yongchao Huang (University of Aberdeen). [arXiv abs](https://arxiv.org/abs/2608.13621) ·
  [HTML v1](https://arxiv.org/html/2608.13621v1)
- Read: abstract, plus the controlled-construction section (index renderings of §7).
- Quote/structure: full time-indexed PIB-VJEPA "exposes the same computational structure" as an HMM —
  "a stochastic context encoder plays the role of an amortized filtering distribution, a probabilistic
  predictor defines latent-state dynamics, and a decoder, inverse target encoder, or induced implicit
  conditional supplies the emission direction"; four levels of correspondence with sufficient
  conditions for exact sequence equivalence. Markov sufficiency is stated as the invariance
  E[sg(q̄_{t+1}) | F_t] = E[sg(q̄_{t+1}) | G_t], which with a conditionally mean-correct transition
  gives the martingale-difference property of the residual.
- The measured boundary, from the controlled construction: "eight states are predictively sufficient
  but redundant, four states are sufficient and minimal for this process, and two states are
  insufficient." Compressing the 3-bit history to the four-state predictive pair drops
  I(H_t; Z_t) from **1.7356 to 1.3378** while I(Z_t; X_{t+1}) stays **0.2807** at the same prediction
  NLL; compressing further removes genuinely needed information (predictive information falls, NLL
  rises — the rendering garbles which two values are compared, so I quote no number there).
- This is a *sufficiency–minimality judge made of three estimable quantities*, not a theorem about
  an unobservable ideal.

## 3. Relative Entropy Estimation in Function Space: Theory and Applications to Trajectory Inference — ICML 2026

- Chao Wang, Luca Nepote, Giulio Franzese, Pietro Michiardi (EURECOM).
  [PMLR 306:129185–129220](https://proceedings.mlr.press/v306/wang26fx.html) ·
  [EURECOM record](https://www.eurecom.fr/en/publication/8726) · [arXiv:2604.20775](https://arxiv.org/abs/2604.20775)
- Read: abstract (three renderings, including the PMLR page).
- Quote: "Trajectory Inference (TI) seeks to recover latent dynamical processes from snapshot data,
  where only independent samples from time-indexed marginals are observed. In applications such as
  single-cell genomics, destructive measurements make **path-space laws non-identifiable** from
  finitely many marginals, leaving **held-out marginal prediction as the dominant but limited
  evaluation protocol**." They then introduce a tractable estimator of the KL between probability
  measures on function space.
- Direct relevance: this is our data type. It states as a published premise what our observed pattern
  (two-step worse than one-step) may be an instance of — the path law is not identified, so a
  multi-step error is partly a property of the estimator, not of the transition.

## 4. Statistical and structural identifiability in representation learning — ICLR 2026

- Walter Nelson, Marco Fumero, Theofanis Karaletsos, Francesco Locatello.
  [ICLR 2026 poster](https://iclr.cc/virtual/2026/poster/10009042) ·
  [OpenReview Wa3cfE3Iay](https://openreview.net/forum?id=Wa3cfE3Iay) · [arXiv:2603.11970](https://arxiv.org/abs/2603.11970) ·
  [code](https://github.com/czi-ai/structural_identifiability)
- Read: abstract + a Chinese paper-note rendering of the theory section (the note is third-party;
  I did not verify its numbers, so none are quoted here).
- Quote: "we formalize it as two distinct concepts: **statistical identifiability** (consistency of
  representations across runs) and **structural identifiability** (alignment of representations with
  some unobserved ground truth)", with model-agnostic definitions of near-identifiability up to ε, and
  a proof that intermediate representations are near-identifiable up to a rigid transformation under
  a near-isometry / bi-Lipschitz decoder assumption (then linear ICA removes the residual linear
  ambiguity).
- This is the exact name for our situation: 81 of 82 training windows from one physical component can
  produce high statistical identifiability with zero structural content, and no existing number in the
  project distinguishes the two.

## 5. An Unfalsifiable Inverse Problem: Latent-Source Identifiability from Non-Stationary Timeseries — NeurIPS 2026

- Mahta Ramezanian-Panahi (Mila). [NeurIPS 2026 page](https://neurips.cc/virtual/2026/loc/sydney/163690) ·
  [author page](https://mahtaao.github.io/bio/)
- Read: the NeurIPS abstract page and the author's publication list.
- Quote: "we argue that when these methods are applied to purely observational scalp-level EEG and
  MEG, the identifiability claim is not falsifiable in the Popperian sense: the scalp inverse problem
  is many-to-one, and no recording channel, source-reconstruction method, or behavioural readout gives
  a method-independent reference against which recovery could be checked." Argument made empirical on
  a synthetic testbed with ground truth.
- Scope limit I read into it **(my inference)**: the argument is aimed at *latent-source* claims on
  data with no ground-truth endpoint. Our panel does have measured terminal populations, so
  *prediction-level* claims stay falsifiable; what becomes unfalsifiable is any **latent-state-level**
  identifiability claim, which is precisely what "the shared hidden transition is reusable" cashes out to.

## 6. What Can Latent World Models Know? Physical Parameter Identifiability (POKEWORLD) — UNVERIFIED venue (arXiv:2607.27017v4, 2026-09)

- Kaizhen Tan, Sizhe Xu, Xin Xu, Siru Tao, Yixiao Li, Hanzhe Hong, Yang Feng, Heqing Du, Zhaonan Wang.
  [arXiv abs](https://arxiv.org/abs/2607.27017) · [project page](https://tantansir.github.io/latent-world-model-identifiability/)
- Read: abstract (v2 and v4 renderings) and appendix §C.2 table.
- Quote (protocol): "A certificate-gated protocol first certifies each parameter as recoverable from
  raw observations, then measures whether it enters the latent, **so a null result can be attributed
  to the objective rather than to the environment**." And the scoring rule: acquisition is "model
  readout over certificate — a comparison to the best simple estimator, since **certificates are lower
  bounds**."
- Two organizing mechanisms: "Inputs limit what can be known, while prediction targets decide what is
  retained." Example row from §C.2: contact stiffness k — linear certificate ≈ 0, recurrent certificate
  0.87, model readout 0.50–0.62.
- Transferable operation **(my inference)**: our "common reference" is already the best simple
  estimator, so the project is one step from this scoring rule; what it lacks is the *certificate*
  step — proving a window's displacement is recoverable from raw observations at all before scoring a
  model on it.
- Risk I flag: in scRNA there is no per-parameter physical quantity, so the certificate collapses to a
  ridge/linear probe whose value may coincide with the common-reference floor, making the gate circular
  unless the probe and the floor are constructed to be independent.

## 7. Meta-iLaD: Identifiable Latent Dynamics via Meta-Learning of Dynamics Environments — ICML 2026

- Yubo Ye, Sweekar Piya, Xiajun Jiang, Linwei Wang (Rochester).
  [PMLR 306:148560–148582](https://proceedings.mlr.press/v306/ye26p.html) ·
  [ICML 2026 poster](https://icml.cc/virtual/2026/poster/60621) · [PMC13626392](https://pmc.ncbi.nlm.nih.gov/articles/PMC13626392/) ·
  [arXiv:2610.27180](https://arxiv.org/html/2610.27180)
- Read: PMLR abstract page and the introduction's positioning paragraph.
- Quote: for locally-stationary latent dynamics F(z_{<t}; c) with environment variable c, "prior
  identifiability results have largely focused on z_t when conditioned on predefined label u of
  dynamics environments", which leaves "reliance on predefined labels that hinder generalization to
  unseen environments, and a limited understanding of the identifiability of F and c". "In contrast,
  Meta-iLaD establishes identifiability for both the latent environment variable c and the dynamics
  function F", without pre-defined environment labels.
- Why it binds our premise: the project's object *is* F and c, but its evidence base has one
  dynamics environment (81/82 windows in one physical component), so the theorem's precondition is
  not met — which is itself a usable verdict rather than a gap to model around.

## 8. Reconstruction vs. Prediction Pre-Training of Discrete Video Representations for Continuous Control — NeurIPS 2026 PTA Workshop

- Ron Kosova, Francesco Croce. [arXiv:2611.24781](https://arxiv.org/abs/2611.24781) ·
  [arXiv listing entry, "Accepted to the PTA Workshop at NeurIPS 2026", 9 pages, 6 figures](https://arxiv.org/list/cs.LG/new?skip=57&show=2000)
- Read: abstract (three renderings).
- Quote: "We present a capacity-matched study isolating this choice: two identical video encoders with
  a shared FSQ bottleneck are trained under autoencoding and V-JEPA objectives on a continuous control
  environment. We introduce a simple asymmetric discretization scheme to apply the same bottleneck to
  the predictive model. The resulting representations exhibit a clear trade-off: the autoencoder
  preserves substantially more physical state information and achieves slightly better one-step latent
  prediction, while the predict[ive objective …]." The second half of that sentence was truncated in
  every rendering I got; **I do not report its numbers or direction.**
- Relevance: this is the "predictability vs reconstruction" question asked as a *capacity-matched
  ablation*, which our pipeline can adopt almost verbatim (Stage-1A reconstruction head vs a prediction
  head at equal parameter count).

## Not adopted, and why

- **Disentangling Continuous-Time Latent Dynamics: Identifiability of Latent SDEs via Diffusion Shifts**
  (Wang et al., NeurIPS 2026 camera-ready, [arXiv:2606.28228](https://arxiv.org/abs/2606.28228)) — "shared
  drift but environment-specific diffusion covariance", identifiability via "two diagonal diffusion
  regimes with pairwise distinct coordinate-wise variance ratios" leaving latent coordinates identified
  "up to permutation, coordinate-wise scaling, and a possible constant shift". Excellent, and its
  verdict on our corpus is the sharp one (one regime ⇒ no identification), but it duplicates Meta-iLaD's
  role and the list is capped at 8.
- **Drive vs. Decay** (NeurIPS 2026, [poster 152058](https://neurips.cc/virtual/2026/loc/sydney/poster/152058)):
  linearised JEPA gradient flow with a per-mode stability ratio μ_i = γ_i/σ_i whose count of unstable
  modes tracks the achievable representation rank. The natural rank judge for the "6 effective DOF"
  matched-probe comparison; displaced by the capacity-matched ablation.
- **From Source Reconstruction to Predictive State Preservation** ([arXiv:2609.01131](https://arxiv.org/abs/2609.01131)):
  "the source-induced predictive state … is sufficient and minimal for exact predictive preservation"
  with terminal prediction loss as distortion (rate–distortion reading). Closest to a sufficiency
  theorem, but it is an AI-native-communication paper and the object there is source coding.

## The single thing to do first

Run the sufficiency–minimality triple of §2 (I(z; next population) vs I(z; start population), plus NLL)
on the 76 held-out windows, with §6's certificate as the entry filter. It needs no new model, it produces
a per-window number rather than a yes/no, and it distinguishes "the latent is insufficient" from "the
latent is redundant" — the two causes the current evidence cannot tell apart.
