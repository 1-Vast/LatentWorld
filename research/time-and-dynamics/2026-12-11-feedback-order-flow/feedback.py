"""Compare pulse-history conditioning with feedback of an already predicted state."""

import warnings

import numpy as np
from scipy.linalg import expm, expm_frechet, solve_discrete_lyapunov
from scipy.optimize import least_squares

from order import aligned_word_mask
from realize import inlet, kernels, realization


NATURAL_RANK = 4
GATE_RANK = 3
RIDGE = 0.015


def response_rows(A, C, n):
    h = np.empty((n, len(C)))
    h[0] = C
    for t in range(1, n):
        h[t] = h[t-1] @ A
    return h


def convolve(light, event_inputs, A, C):
    """Each input direction shares the same learned natural response basis."""
    h = response_rows(A, C, len(light))
    impulses = np.zeros((len(light), event_inputs.shape[1]))
    impulses[light] = event_inputs
    out = np.zeros((len(light), len(C), impulses.shape[1]))
    for i in range(len(C)):
        for j in range(impulses.shape[1]):
            out[1:, i, j] = np.convolve(impulses[:, j], h[:, i])[:len(light)-1]
    return out.reshape(len(light), -1)


def single_state(light, A, b):
    s = np.zeros((len(light) + 1, len(b)))
    for t, pulse in enumerate(light):
        s[t+1] = A @ s[t] + pulse * b
    return s


def data_for_fit(fields):
    train = []
    for f in fields:
        mask, _ = aligned_word_mask(f.light)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            y = np.nanmean(f.y, axis=0)
        mask &= np.isfinite(y) & ~f.light
        assert mask.any()
        train.append((f, y, mask))
    root_weight = np.concatenate([np.full(m.sum(), 1 / np.sqrt(len(train) * m.sum())) for _, _, m in train])
    return train, root_weight


def fit_linear(x, y, w, strength):
    col = np.sqrt(np.maximum((w**2) @ x**2, 1e-10))
    design = x / col * w[:, None]
    beta = np.linalg.solve(design.T @ design + strength * np.eye(x.shape[1]), design.T @ (w * y))
    return beta / col, col


def update_bound(A, K, Q):
    """Common contraction metric for every event spacing of at least three minutes."""
    metric = solve_discrete_lyapunov(A.T, np.eye(len(A)))
    L = np.linalg.cholesky(metric).T
    reverse = np.linalg.inv(L)
    dark = np.linalg.norm(L @ A @ reverse, 2)
    anchor = L @ np.linalg.matrix_power(A, 3) @ reverse
    correction = L @ (A @ A) @ (K @ Q) @ reverse
    limit = (1 + np.linalg.norm(anchor, 2)) / 2
    assert dark < 1.0 and limit < 1.0
    before = float(np.linalg.norm(anchor + correction, 2))
    if before <= limit:
        amount = 1.0
    else:
        low, high = 0.0, 1.0
        for _ in range(64):
            mid = (low + high) / 2
            if np.linalg.norm(anchor + mid * correction, 2) <= limit:
                low = mid
            else:
                high = mid
        amount = low
    after = float(np.linalg.norm(anchor + amount * correction, 2))
    return K * amount, dict(retention=amount, dark_norm=float(dark), raw_gap3_norm=before, final_gap3_norm=after)


def recurrent(light, A, b, C, D, Q, K, grad=False, initial=None, erase=None):
    n, width = len(light), len(b)
    x = np.zeros(width) if initial is None else initial.copy()
    derivative = np.zeros((width, K.size))
    step = A + K @ Q
    y = np.empty(n)
    J = np.empty((n, K.size)) if grad else None
    export = np.empty((n+1, width))
    for t, pulse in enumerate(light):
        export[t] = x
        y[t] = C @ x + D * pulse
        if grad:
            J[t] = C @ derivative
        if pulse and t != erase:
            gate = Q @ x
            if grad:
                derivative = step @ derivative + np.kron(np.eye(width), gate[None])
            x = step @ x + b
        else:
            x = A @ x + b * pulse
            if grad:
                derivative = A @ derivative
    export[n] = x
    return y, export, J


def fit_contractive(train, w, target, A, b, C, D):
    """Fit the event update in a fixed Lyapunov metric without post-fit clipping."""
    width = len(b)
    identity = np.eye(width)
    L = np.linalg.cholesky(solve_discrete_lyapunov(A.T, identity)).T
    Linv = np.linalg.inv(L)
    tri = np.triu_indices(width, 1)
    n_rot = len(tri[0])
    directions = np.zeros((n_rot+width, width, width))
    for j, (row, col) in enumerate(zip(*tri)):
        directions[j, row, col], directions[j, col, row] = 1., -1.
    for j in range(width):
        directions[n_rot+j, j, j] = -1.
    old = [single_state(f.light, A, b)[:-1] for f, _, _ in train]
    add = np.concatenate([s[m] @ C for s, (_, _, m) in zip(old, train)])
    design = np.concatenate([convolve(f.light, s[f.light], A, C)[m]
                             for s, (f, _, m) in zip(old, train)])
    a3 = np.linalg.matrix_power(A, 3)
    lo = np.r_[np.full(n_rot, -1.5), np.zeros(width)]
    hi = np.r_[np.full(n_rot, 1.5), np.full(width, 3.)]
    guess = np.r_[np.zeros(n_rot), np.full(width, 0.01)]
    result, receipt = {}, {}
    for name in ("quadratic", "recursive"):
        def gated(theta, grad=False):
            generator = np.einsum("j,jrs->rs", theta, directions)
            if grad:
                tangent = [A @ Linv @ expm_frechet(generator, d, compute_expm=False) @ L
                           for d in directions]
                return np.stack(tangent).reshape(len(theta), -1).T
            return A @ Linv @ expm(generator) @ L - A

        def objective(theta):
            K = gated(theta)
            if name == "quadratic":
                y = add + design @ K.ravel()
            else:
                y = np.concatenate([recurrent(f.light, A, b, C, D, identity, K)[0][m] for f, _, m in train])
            return np.r_[w * (y - target), np.sqrt(0.0005) * theta]

        def jacobian(theta):
            dy = design
            if name == "recursive":
                K = gated(theta)
                dy = np.concatenate([recurrent(f.light, A, b, C, D, identity, K, True)[2][m]
                                     for f, _, m in train])
            return np.vstack((w[:, None] * (dy @ gated(theta, True)),
                              np.sqrt(0.0005) * np.eye(len(theta))))

        direction = np.linspace(-.5, .5, len(guess))
        increment = 1e-6 * direction
        np.testing.assert_allclose((objective(guess + increment) - objective(guess - increment)) / 2e-6,
                                   jacobian(guess) @ direction, atol=1e-8, rtol=1e-5)
        optimum = least_squares(objective, guess, jac=jacobian, bounds=(lo, hi), max_nfev=100,
                                ftol=1e-7, xtol=1e-7, gtol=1e-7)
        K = gated(optimum.x)
        norm = float(np.linalg.norm(L @ (a3 + A @ A @ K) @ Linv, 2))
        assert norm < 1.0
        result["contractive_" + name] = K
        receipt[name] = dict(free_parameters=len(guess), event_gap3_norm=norm,
                             objective=float(np.linalg.norm(optimum.fun)**2),
                             objective_start=float(np.linalg.norm(objective(guess))**2),
                             evaluations=int(optimum.nfev), converged=bool(optimum.success),
                             conditional_optimality=float(optimum.optimality),
                             fitted_rotation=optimum.x[:n_rot].tolist(),
                             fitted_damping=optimum.x[n_rot:].tolist())
    return result, receipt


def fit(train_fields, frozen_fir):
    A, _, C, D, *_ = realization(kernels(frozen_fir), NATURAL_RANK)
    D = float(D[0])
    train, w = data_for_fit(train_fields)
    y = np.concatenate([v[m] for _, v, m in train])
    x = np.concatenate([convolve(f.light, np.ones((f.light.sum(), 1)), A, C)[m]
                        for f, _, m in train])
    b, _ = fit_linear(x, y, w, RIDGE)
    base = [single_state(f.light, A, b)[:-1] for f, _, _ in train]
    points = np.concatenate([r[f.light] for r, (f, _, _) in zip(base, train)])
    _, spectrum, V = np.linalg.svd(points, full_matrices=False)
    Q = V[:GATE_RANK]
    target = y - x @ b
    event_traces = [inlet(f.light)[f.light, 1:] for f, _, _ in train]
    designs = []
    for choices in (event_traces, [p[f.light] @ Q.T for p, (f, _, _) in zip(base, train)]):
        designs.append(np.concatenate([convolve(f.light, g, A, C)[m] for (f, _, m), g in zip(train, choices)]))
    lt, scale_t = fit_linear(designs[0], target, w, RIDGE)
    kt, scale_k = fit_linear(designs[1], target, w, RIDGE)
    ranks = [np.linalg.svd(z * w[:, None] / s, compute_uv=False).tolist()
             for z, s in zip(designs, (scale_t, scale_k))]
    K, bound = update_bound(A, kt.reshape(len(b), GATE_RANK), Q)

    def objective(theta, grad=False):
        K1 = theta.reshape(K.shape) / scale_k.reshape(K.shape)
        val = []
        for f, _, m in train:
            p, _, jac = recurrent(f.light, A, b, C, D, Q, K1, grad)
            val.append(jac[m] if grad else p[m])
        if grad:
            top = np.concatenate(val) * w[:, None] / scale_k
            return np.vstack((top, np.sqrt(RIDGE) * np.eye(K.size)))
        return np.r_[w * (np.concatenate(val) - y), np.sqrt(RIDGE) * theta]

    # Common source initialization and regularization; any final stabilization uses the declared metric.
    seed = K.ravel() * scale_k
    direction = np.linspace(-.5, .5, len(seed))
    delta = 1e-6 * direction
    np.testing.assert_allclose((objective(seed + delta) - objective(seed - delta)) / 2e-6,
                               objective(seed, True) @ direction, atol=1e-7, rtol=1e-5)
    opt = least_squares(objective, seed, jac=lambda p: objective(p, True), max_nfev=45)
    trained, trained_bound = update_bound(A, (opt.x / scale_k).reshape(K.shape), Q)
    p = dict(A=A, b=b, C=C, D=D, Q=Q, K=K, feedback=trained,
             unrestricted_pairs=kt.reshape(K.shape), trace=lt.reshape(K.shape))
    additional, contractive_receipt = fit_contractive(train, w, y, A, b, C, D)
    p.update(additional)
    return p, dict(reach_singular=spectrum.tolist(), fit_design_singular=ranks, bound=bound,
                   fit_feedback_bound=trained_bound, optimizer_evaluations=int(opt.nfev),
                   objective_end=float(np.mean(objective(trained.ravel() * scale_k)**2)),
                   contractive=contractive_receipt,
                   training_minutes={f.name: int(m.sum()) for f, _, m in train})


def simulate(light, p, erase=None):
    A, b, C, D, Q = [p[k] for k in ("A", "b", "C", "D", "Q")]
    base = single_state(light, A, b)
    additive = base[:-1] @ C + D * light
    events = base[:-1][light] @ Q.T
    out = dict(learned_additive=additive)
    out["input_trace"] = additive + convolve(light, inlet(light)[light, 1:], A, C) @ p["trace"].ravel()
    out["pairs_unrestricted"] = additive + convolve(light, events, A, C) @ p["unrestricted_pairs"].ravel()
    for name, K in (("same_K", p["K"]), ("refit_K", p["feedback"])):
        pair = convolve(light, events, A, C) @ K.ravel()
        out["pairs_" + name] = additive + pair
        rec, states, _ = recurrent(light, A, b, C, D, Q, K)
        out["recursion_" + name] = rec
        split = np.flatnonzero(light)[0] + 1
        replay, _, _ = recurrent(light[split:], A, b, C, D, Q, K, initial=states[split])
        np.testing.assert_allclose(replay, rec[split:], atol=1e-11, rtol=0)
        first_two = np.flatnonzero(light)[:3]
        end = first_two[2] + 1 if len(first_two) > 2 else len(light)
        np.testing.assert_allclose(out["pairs_" + name][:end], rec[:end], atol=1e-10, rtol=0)
    for name in ("quadratic", "recursive"):
        K = p["contractive_" + name]
        out["contractive_pairs_" + name] = additive + convolve(light, base[:-1][light], A, C) @ K.ravel()
        y, _, _ = recurrent(light, A, b, C, D, np.eye(len(b)), K)
        out["contractive_recursion_" + name] = y
        np.testing.assert_allclose(out["contractive_pairs_" + name][:end], y[:end], atol=1e-10, rtol=0)
    if erase is not None:
        out["refit_probe_no_feedback"] = recurrent(light, A, b, C, D, Q, p["feedback"], erase=erase)[0]
    return out
