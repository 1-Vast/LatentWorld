# EM12 revision C · bounded update on paired support

## Evidence and motivation

[Revision B validation](grid.json) gives 0.79179 for the mean of four error ratios versus 0.80733 with A. B loses to A on Jerber disjoint support. It has no bound on repeated amplification of centered deviations, and a Gaussian retrieval can move zero to a nonzero vector. We have no evidence that amplification caused the measured deficit. The new test is whether keeping support and the residual in a common normalized geometry helps transferable state propagation. No external forecasts have been generated yet.

Source rule: Tan et al. https://doi.org/10.1109/TPAMI.2025.3566420 §IV Eqs. 4–6 learns gated updates between current and historical embeddings. DECODE https://doi.org/10.1109/TPAMI.2026.3683469 Algorithm 1 uses evidence for expert influence. Tian et al. https://link.springer.com/article/10.1007/s11263-025-02601-5 Eqs. 4–5 reconstruct features by attending to a related representation. Code and paper reading limits are in model-lineage.md.
Target premise: Complementary coordinates not expressed by a single edge may be useful later. Query-independent support allows a fixed conditional linear map, an exact sensitivity test and composition without a common donor across edges. Repeated centered states can sometimes grow in real data. Strict contraction may underfit these cases.
Target evidence: [Observed comparison and missing guarantee](orthogonal-card.md#evidence-and-motivation)
Direct transfer: The alignment of an input image and a style perturbation does not identify the changes in a growing population. The B control is already an adapted paired reconstruction. Its shared additive correction is useful on some source panels. The traffic posterior inputs are absent. Retain B and A as controls.
Target delta: Each support panel is split isometrically into paired sample coordinates and residual coordinates. Apply a gated orthogonal exchange only to the residual and a history state, then pull both contributions back to the target. Learn a single set of edge weights from complete source query vectors, and retain this set without gradient updates on other studies. The zero-carry limit removes the historical contribution. If the pairs vanish, only per-coordinate exchange remains.
Decisive comparison: On fixed source validation evaluate against B, A, a refitted zero-history network, learned constant coupling, dropped history at inference, zero pairing, same-budget direct and controlled exchanges. Test the exact energy balance and two-step reduction, three or more steps, and true observation replacement. A lower four-cell validation score than B qualifies C as the lead. A tie or loss retains B and a stability result for C. The external studies remain sealed until the arrangement is fixed.

## Construction

Use column vectors here. Remove each training edge's own means from the paired matrices X,Y. Divide each by the root mean square of its row norms, with the zero matrix mapped to zero. This scales the supports only. For S in {X,Y} let

    Q_S = (I + SᵀS/λ)^(−1/2)             E_S = S Q_S / √λ
    u = Q_X v                            z = E_X v
    s = √(1 − a²)                        w = a u + s k h
    v′ = E_Yᵀ z + Q_Y w                 h′ = s u − a k h

All products between equally shaped gate and state vectors are coordinatewise. The initial state is (x, 0) with x the displacement from a training stage. a is a bounded interpolation between pooled and learned local transfer. k is a signed bounded coefficient. λ is positive and learned jointly. A rectangular factorization uses at most the number of paired support rows per edge. Different edges need the same feature coordinates and ordering. They can have different support donors. No link between support row IDs is required across edges.

Since J_S = [Q_S, E_S] stacked vertically has orthonormal columns, J_X preserves energy and J_Yᵀ can only reduce it. A per-coordinate reflection preserves energy after gating h. With b = [w,z] stacked vertically,

    ||v′||² + ||h′||² = ||v||² + ||h||² − Σ(1−k²)h² − ||(I−J_Y J_Yᵀ)b||².

The result concerns both channels together in one coordinate system and fixed conditioning. The observed output alone may increase. Adding the fitted stage mean or injecting an observation changes the comparison. For two steps, v₂=(A₂A₁+C₂B₁)x for visible, history-write and history-read blocks A, B, C. No two-step test can detect the term −a k h in the write to h₂ when h starts at zero. We will examine longer results and the version omitting this term.

## Prior audit

Closest prior: Search on 12 December 2026 located [regularized CCA](https://pmc.ncbi.nlm.nih.gov/articles/PMC10274416/), [kinetic variational operators](https://pubmed.ncbi.nlm.nih.gov/31042914/), [partial autocorrelations](https://pmc.ncbi.nlm.nih.gov/articles/PMC2748961/), [dilations for nonstationary processes](https://www.mdpi.com/1099-4300/20/9/717), [the Julia operator](https://arxiv.org/abs/1803.09329) and the corresponding time-varying scattering section in [Bilbao 2005](https://doi.org/10.1109/LSP.2005.845602), §II. The latter was identified by independent review. The regularized cross operator, reflection and memory feedback are established. Searches covered names and equations at different depths, without an exhaustive forward citation graph.
Remaining difference: Couple the paired support pullback and its residual to the same conditional orthogonal memory section, train on physically timed unpaired population contexts, and test the result on unrelated supported donors. Only a consistent advantage beyond the scope-matched controls could justify advancing that integration as an innovation.
Disposition: test-adaptation
