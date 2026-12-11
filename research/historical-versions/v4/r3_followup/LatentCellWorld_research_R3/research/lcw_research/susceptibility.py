"""Fixed-coordinate shared response operators for UNPAIRED endpoint populations.

delta_mu_j = G b(q_j,c_j) + Sigma_j H_self q_j + C_j H_neighbor q_j.

Sigma is an observed source-state statistic. H maps FIXED action descriptors to
a statistical field and is shared across conditions. C is an observed spatial
edge cross-moment: its use is an additional hypothesis, not a force identity.
No parameter is a physical velocity or an identified causal gene interaction.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from lcw_mechanism.world.state import finite_array
from lcw_mechanism.world.identifiability import residual_rank_certificate, estimability_error


@dataclass(frozen=True)
class ResponseReference:
    self_operator: np.ndarray
    neighbor_operator: np.ndarray | None
    coordinate_id: str
    action_schema_id: str
    training_units: tuple[str, ...]
    kind: str = "response_field_map"

    def __post_init__(self):
        if self.kind != "response_field_map":
            raise ValueError("Static precision/correlation is NOT a response-field map")
        if not self.coordinate_id or not self.action_schema_id or not self.training_units:
            raise ValueError("Reference coordinate/action and training-unit provenance required")
        h = finite_array(self.self_operator, ndim=2).copy()
        h.setflags(write=False)
        object.__setattr__(self, "self_operator", h)
        if self.neighbor_operator is not None:
            n = finite_array(self.neighbor_operator, ndim=2).copy()
            if n.shape != h.shape:
                raise ValueError("Reference operator shapes differ")
            n.setflags(write=False)
            object.__setattr__(self, "neighbor_operator", n)


def _validate(covariances, actions, contexts=None, spatial=None):
    cov = finite_array(covariances, ndim=3, name="source covariances")
    q = finite_array(actions, ndim=2, name="reference-contrasted action")
    j, k, k2 = cov.shape
    if k != k2 or j != len(q):
        raise ValueError("Expected source covariances [J,K,K], contrasted actions [J,A]")
    scale = np.max(np.abs(cov), axis=(1, 2))
    scaled = np.divide(cov, scale[:, None, None], out=np.zeros_like(cov), where=scale[:, None, None] > 0)
    if np.max(np.abs(scaled - scaled.swapaxes(1, 2))) > 1e-9:
        raise ValueError("Source covariances must be symmetric")
    if np.min(np.linalg.eigvalsh(scaled)) < -1e-8:
        raise ValueError("Source covariances must be positive semidefinite; no silent repair")
    c = np.empty((j, 0)) if contexts is None else np.asarray(contexts, dtype=float)
    if c.ndim != 2 or len(c) != j or not np.isfinite(c).all():
        raise ValueError("Context rows differ")
    cw = None if spatial is None else finite_array(spatial, ndim=3, name="observed edge cross-moments")
    if cw is not None and cw.shape != cov.shape:
        raise ValueError("Spatial cross-moments must align with source coordinates")
    return cov, q, c, cw


def build_design(covariances, actions, contexts=None, spatial=None):
    cov, q, c, cw = _validate(covariances, actions, contexts, spatial)
    k = cov.shape[1]
    # Action contrast q is always present. Context has no effect at q=0.
    nuisance_features = np.concatenate([q, (q[:, :, None] * c[:, None, :]).reshape(len(q), -1)], axis=1)
    b = np.vstack([np.kron(v[None, :], np.eye(k)) for v in nuisance_features])
    xs = np.vstack([np.kron(a[None, :], s) for a, s in zip(q, cov)])
    xn = None if cw is None else np.vstack([np.kron(a[None, :], s) for a, s in zip(q, cw)])
    return b, xs, xn


class SharedSusceptibility:
    """Small convex estimator with explicit data-rank diagnostics.

    Training rows are populations. Their K output entries are stacked equations,
    not K biological replicates. fit accepts observed target *means*, not fake
    cell pairs. A positive ridge selects a stable solution, not unique biology.
    """
    def __init__(self, *, alpha=1e-3, include_spatial=False,
                 coordinate_id="", action_schema_id=""):
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be nonnegative")
        if not coordinate_id or not action_schema_id:
            raise ValueError("Coordinate and fixed action schema identifiers are required")
        self.alpha, self.include_spatial = float(alpha), bool(include_spatial)
        self.coordinate_id, self.action_schema_id = coordinate_id, action_schema_id
        self.beta_ = None

    def fit(self, covariances, actions, delta_means, *, contexts=None,
            spatial=None, population_weights=None, split="train", mode="refit",
            reference: ResponseReference | None = None, tether=0.0,
            training_units=None):
        if split != "train" or self.beta_ is not None:
            raise ValueError("Fit once on training populations; use a fresh model per fold")
        cov, q, c, cw = _validate(covariances, actions, contexts, spatial)
        if self.include_spatial != (cw is not None):
            raise ValueError("Spatial mode requires actual source edge statistics for every population")
        y = finite_array(delta_means, ndim=2, name="observed unpaired endpoint mean differences")
        j, k, _ = cov.shape
        if y.shape != (j, k):
            raise ValueError("delta_means must be [J,K] in the exact same fixed coordinates")
        if training_units is None or len(training_units) != j or any(not x for x in training_units):
            raise ValueError("One biological-unit ID per population is required")
        if mode not in {"refit", "frozen", "tethered", "zero"}:
            raise ValueError("mode must be refit/frozen/tethered/zero; random initialization has no role in a convex fit")
        if not np.isfinite(tether) or tether < 0:
            raise ValueError("tether must be nonnegative")
        if mode in {"frozen", "tethered"} and reference is None:
            raise ValueError("An actual earlier response reference is required")
        if mode == "tethered" and tether == 0:
            raise ValueError("tethered requires positive tether")
        if reference is not None:
            if reference.coordinate_id != self.coordinate_id or reference.action_schema_id != self.action_schema_id:
                raise ValueError("Reference coordinates or action schema differ")
            if reference.self_operator.shape != (k, q.shape[1]):
                raise ValueError("Reference self operator dimensions differ")
            if self.include_spatial != (reference.neighbor_operator is not None):
                raise ValueError("Reference spatial mode differs")
        b, xs, xn = build_design(cov, q, c, cw)
        xm = xs if xn is None else np.column_stack([xs, xn])
        self.rank_certificate_ = residual_rank_certificate(xm, b)
        self.rank_certificate_["self_given_direct_and_neighbor"] = residual_rank_certificate(xs, b if xn is None else np.column_stack([b, xn]))
        if xn is not None:
            self.rank_certificate_["neighbor_given_direct_and_self"] = residual_rank_certificate(xn, np.column_stack([b, xs]))
        self.rank_certificate_["n_populations"] = j
        self.rank_certificate_["n_biological_units"] = len(set(training_units))
        self.rank_certificate_["action_rank"] = int(np.linalg.matrix_rank(q))
        w = np.ones(j) if population_weights is None else finite_array(population_weights, ndim=1)
        if w.shape != (j,) or (w <= 0).any():
            raise ValueError("Positive population weights required; aggregate units before assigning them")
        w = w / w.max()
        w = w / w.sum()
        sw = np.repeat(np.sqrt(w), k)
        self.nuisance_dim_, self.mechanism_dim_ = b.shape[1], xm.shape[1]
        self.k_, self.a_, self.context_dim_ = k, q.shape[1], c.shape[1]
        self.training_design_ = np.column_stack([b, xm])
        target = y.ravel()
        ref = np.zeros(xm.shape[1])
        if reference is not None:
            ref = reference.self_operator.ravel(order="F")
            if self.include_spatial:
                ref = np.r_[ref, reference.neighbor_operator.ravel(order="F")]
        if mode in {"frozen", "zero"}:
            fixed = ref if mode == "frozen" else np.zeros_like(ref)
            bw, yw = sw[:, None] * b, sw * (target - xm @ fixed)
            coef = np.linalg.lstsq(np.vstack([bw, np.sqrt(self.alpha) * np.eye(b.shape[1])]),
                                   np.r_[yw, np.zeros(b.shape[1])], rcond=None)[0]
            beta = np.r_[coef, fixed]
        else:
            xw, yw = sw[:, None] * self.training_design_, sw * target
            p = xw.shape[1]
            design = [xw, np.sqrt(self.alpha) * np.eye(p)]
            targets = [yw, np.zeros(p)]
            if mode == "tethered":
                t = np.zeros((xm.shape[1], p))
                t[:, b.shape[1]:] = np.sqrt(tether) * np.eye(xm.shape[1])
                design.append(t)
                targets.append(np.sqrt(tether) * ref)
            beta = np.linalg.lstsq(np.vstack(design), np.concatenate(targets), rcond=None)[0]
        if not np.isfinite(beta).all():
            raise FloatingPointError("Nonfinite fit; diagnose scale and rank")
        beta.setflags(write=False)
        self.training_design_.setflags(write=False)
        self.beta_ = beta
        self.mode_, self.training_units_ = mode, tuple(training_units)
        self.self_operator_ = beta[b.shape[1]:b.shape[1] + k * q.shape[1]].reshape((k, q.shape[1]), order="F")
        self.neighbor_operator_ = beta[b.shape[1] + k * q.shape[1]:].reshape((k, q.shape[1]), order="F") if xn is not None else None
        return self

    def predict_components(self, covariances, actions, *, contexts=None, spatial=None):
        if self.beta_ is None:
            raise RuntimeError("Model has not been fitted")
        cov, q, c, cw = _validate(covariances, actions, contexts, spatial)
        if (cov.shape[1], q.shape[1], c.shape[1]) != (self.k_, self.a_, self.context_dim_):
            raise ValueError("Prediction coordinates changed")
        if self.include_spatial != (cw is not None):
            raise ValueError("Prediction needs the same declared spatial information")
        b, xs, xn = build_design(cov, q, c, cw)
        pb, ps = b.shape[1], xs.shape[1]
        direct = (b @ self.beta_[:pb]).reshape(len(q), self.k_)
        own = (xs @ self.beta_[pb:pb + ps]).reshape(len(q), self.k_)
        neighbor = np.zeros_like(own) if xn is None else (xn @ self.beta_[pb + ps:]).reshape(len(q), self.k_)
        full = np.column_stack([b, xs] if xn is None else [b, xs, xn])
        return {"delta_mean": direct + own + neighbor, "action_main_effect": direct,
                "self_effect": own, "neighbor_effect": neighbor,
                "linear_estimability_error": estimability_error(self.training_design_, full).reshape(len(q), self.k_)}

    def predict(self, covariances, actions, *, contexts=None, spatial=None):
        return self.predict_components(covariances, actions, contexts=contexts, spatial=spatial)["delta_mean"]

    def export_reference(self):
        if self.beta_ is None:
            raise RuntimeError("Fit first")
        return ResponseReference(self.self_operator_, self.neighbor_operator_, self.coordinate_id,
                                 self.action_schema_id, tuple(sorted(set(self.training_units_))))


def altered_reference(reference: ResponseReference, mode: str, *, seed: int):
    """Inference/frozen-refit controls; no coordinate relabeling at the readout.

    A row permutation keeps the Frobenius norm but deliberately breaks program
    alignment. A random matrix is norm matched. Neither is a learned mechanism.
    """
    # Separate the control stream from a synthetic generator using the same
    # user seed; otherwise a "random" operator can accidentally equal ground truth.
    rng = np.random.default_rng(np.random.SeedSequence([seed, 902101]))
    def alter(h):
        if h is None:
            return None
        if mode == "zero":
            return np.zeros_like(h)
        if mode == "permuted":
            order = rng.permutation(len(h))
            if len(order) > 1 and np.array_equal(order, np.arange(len(order))):
                order = np.roll(order, 1)
            return h[order]
        if mode == "random_frozen":
            random = rng.normal(size=h.shape)
            return random * np.linalg.norm(h) / max(np.linalg.norm(random), 1e-12)
        raise ValueError("Unknown destructive control")
    return ResponseReference(alter(reference.self_operator), alter(reference.neighbor_operator),
                             reference.coordinate_id, reference.action_schema_id, reference.training_units)
