"""Transport centered population states between observed progression frames."""

import numpy as np


ARMS = ("fixed", "ordered", "line", "split_line", "full_ridge")


def normalized(x):
    norm = np.linalg.norm(x)
    if norm <= 1e-10:
        raise ValueError("The reference axis is undefined")
    return x / norm


def rotation(u, v, fraction=1.0):
    """Column-vector rotation, with identity outside the reference plane."""
    cosine = np.clip(u @ v, -1.0, 1.0)
    if cosine > 1 - 1e-12:
        return np.eye(len(u))
    if cosine < -1 + 1e-12:
        anchor = np.eye(len(u))[np.argmin(np.abs(u))]
        w = normalized(anchor - u * (anchor @ u))
    else:
        w = normalized(v - cosine * u)
    angle = fraction * np.arccos(cosine)
    return (np.eye(len(u)) + (np.cos(angle) - 1) * (np.outer(u, u) + np.outer(w, w)) +
            np.sin(angle) * (np.outer(w, u) - np.outer(u, w)))


def reference(mean):
    """At each visit use the latest resolved train-side mean RNA displacement."""
    axis = np.empty_like(mean)
    axis[:, 0] = normalized((mean[:, 1] - mean[:, 0]).mean(0))
    axis[:, 1] = [normalized(x) for x in mean[:, 1] - mean[:, 0]]
    axis[:, 2] = [normalized(x) for x in mean[:, 2] - mean[:, 1]]
    return axis


def regression(x, y, multiplier=1.0):
    gram = x @ x.T
    amount = max(float(np.trace(gram) / len(x)), 1e-10)
    return x.T @ np.linalg.solve(gram + multiplier * amount * np.eye(len(x)), y)


def model(train, axis, name):
    arms, _, width = axis.shape
    axes = axis.copy()
    transfers = np.empty((arms, 2, width, width))
    all_rotations = np.empty_like(transfers)
    factors = np.zeros((arms, 2))
    for a in range(arms):
        if name in ("line", "split_line"):
            for t in (1, 2):
                if axes[a, t] @ axes[a, t - 1] < 0:
                    axes[a, t] *= -1
        u = axes[a]
        orthogonal = (np.repeat(np.eye(width)[None], 2, axis=0)
                      if name in ("fixed", "full_ridge") else
                      np.stack([rotation(u[t], u[t + 1]) for t in (0, 1)]))
        left, right = train[:, a, :2], train[:, a, 1:]
        valid = np.isfinite(left).all(2) & np.isfinite(right).all(2)
        x, y = left[valid], right[valid]
        stage = np.where(valid)[1]
        proj = np.einsum("ni,ni->n", x, u[stage])[:, None] * u[stage]
        if name == "full_ridge":
            transfers[a] = np.eye(width) + regression(x, y - x, multiplier=1.0)
        else:
            future = np.einsum("ni,nij->nj", y, orthogonal[stage])
            ablate = [proj, x - proj] if name == "split_line" else [x, x]
            factors[a] = [np.clip((f * future).sum() / max(np.square(f).sum(), 1e-10), 0.01, 1.5)
                          for f in ablate]
            for t in (0, 1):
                p = np.outer(u[t], u[t])
                decay = factors[a, 0] * p + factors[a, 1] * (np.eye(width) - p)
                transfers[a, t] = decay @ orthogonal[t].T
        all_rotations[a] = orthogonal
    return transfers, axes, all_rotations, factors


def readout(z, y):
    means, heads = [], []
    for a in range(z.shape[1]):
        valid = np.isfinite(z[:, a]).all(1) & np.isfinite(y[:, a]).all(1)
        means.append(y[valid, a].mean(0))
        heads.append(regression(z[valid, a], y[valid, a] - means[-1]))
    return np.array(means), np.array(heads)


def predict(z, head, mu):
    return np.einsum("nai,aij->naj", z, head) + mu


def phase_part(x, axis):
    return np.einsum("nai,ai->na", x, axis)[..., None] * axis[None]


def direct(x, y, test):
    """Read each action from the exact same supplied observations, without rollout."""
    outcomes = []
    for a in range(y.shape[1]):
        valid = np.isfinite(x[:, a]).all(1) & np.isfinite(y[:, a]).all(1)
        mean = x[valid, a].mean(0)
        scale = np.maximum(x[valid, a].std(0), 0.15)
        base = y[valid, a].mean(0)
        slope = regression((x[valid, a] - mean) / scale, y[valid, a] - base)
        outcomes.append(base + ((test[:, a] - mean) / scale) @ slope)
    return np.stack(outcomes, axis=1)


def run_fold(z, raw, y, train, held):
    centers = np.nanmean(z[train], axis=0)
    axis = reference(centers)
    state = z - centers
    mu, head = readout(state[train, :, -1], y[train])
    start, observed = state[held, :, 0], state[held, :, 1]
    modes = {}
    arrays = dict(start=start, observed_cut=observed, head=head, response_mean=mu, axis=axis)
    modes["observed_final"] = predict(state[held, :, -1], head, mu)
    for name in ARMS:
        T, chart, orthogonal, factors = model(state[train], axis, name)
        lift = lambda x, t: np.einsum("nai,aij->naj", x, T[:, t])
        cut = lift(start, 0)
        final = lift(cut, 1)
        modes[name] = predict(final, head, mu)
        modes[name + "_one"] = predict(lift(observed, 1), head, mu)
        if name == "line":
            g = phase_part(cut - start, chart[:, 1])
            r = cut - start - g
            modes.update(
                skip_first=predict(lift(start, 1), head, mu),
                line_swap_axis=predict(lift(start + np.roll(g, 1, axis=0) + r, 1), head, mu),
                line_swap_normal=predict(lift(start + g + np.roll(r, 1, axis=0), 1), head, mu),
                line_swap_both=predict(lift(start + np.roll(g + r, 1, axis=0), 1), head, mu),
            )
            innovation = observed - cut
            in_axis = phase_part(innovation, chart[:, 1])
            in_normal = innovation - in_axis
            both_observed = np.flatnonzero(np.isfinite(observed).all(axis=(1, 2)))
            peer = np.arange(len(held))
            peer[both_observed] = np.roll(both_observed, 1)
            wrong_full = lift(cut + innovation[peer], 1)
            modes.update(
                line_update_axis=predict(lift(cut + in_axis, 1), head, mu),
                line_update_normal=predict(lift(cut + in_normal, 1), head, mu),
                line_update_full=predict(lift(observed, 1), head, mu),
                line_update_swap=predict(wrong_full, head, mu),
                line_update_swap_axis=predict(lift(cut + in_axis[peer] + in_normal, 1), head, mu),
                line_update_swap_normal=predict(lift(cut + in_axis + in_normal[peer], 1), head, mu),
            )
            one_delta = lift(observed, 1) - observed
            one_axis = phase_part(one_delta, chart[:, 2])
            one_normal = one_delta - one_axis
            terminal_innovation = state[held, :, -1] - lift(observed, 1)
            terminal_axis = phase_part(terminal_innovation, chart[:, 2])
            terminal_normal = terminal_innovation - terminal_axis
            modes.update(
                one_skip=predict(observed, head, mu),
                one_swap_axis=predict(observed + np.roll(one_axis, 1, axis=0) + one_normal, head, mu),
                one_swap_normal=predict(observed + one_axis + np.roll(one_normal, 1, axis=0), head, mu),
                one_update_axis=predict(lift(observed, 1) + terminal_axis, head, mu),
                one_update_normal=predict(lift(observed, 1) + terminal_normal, head, mu),
                one_update_swap=predict(lift(observed, 1) + np.roll(terminal_innovation, 1, axis=0), head, mu),
            )
        arrays.update({f"{name}_{k}": v for k, v in dict(
            transfer=T, chart=chart, rotation=orthogonal, factor=factors, cut=cut, final=final).items()})
        if name == "line":
            arrays["observation_peer_index"] = peer
    modes["zero_state"] = np.broadcast_to(mu, y[held].shape).copy()
    modes["skip_both"] = predict(start, head, mu)
    for name, values in (("native", z), ("raw", raw)):
        modes[f"direct_{name}"] = direct(values[train, :, 0], y[train], values[held, :, 0])
        modes[f"direct_{name}_cut"] = direct(values[train, :, 1], y[train], values[held, :, 1])
        modes[f"direct_{name}_final"] = direct(values[train, :, 2], y[train], values[held, :, 2])
        both = values[:, :, :2].reshape(*values.shape[:2], -1)
        modes[f"direct_{name}_updated"] = direct(both[train], y[train], both[held])
        second = values[:, :, 1:].reshape(*values.shape[:2], -1)
        modes[f"direct_{name}_from_cut_updated"] = direct(second[train], y[train], second[held])
    return modes, arrays
