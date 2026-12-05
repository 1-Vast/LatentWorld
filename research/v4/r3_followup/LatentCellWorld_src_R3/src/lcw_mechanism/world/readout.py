from __future__ import annotations
import numpy as np
from .state import finite_array


class RidgeReadout:
    """Training-only expression readout for a frozen representation.

    Fit hyperparameters on INNER training/validation units. Fit split is asserted
    here; actual split provenance remains the caller's responsibility. Raw and
    projected outputs are different evaluation arms, never silently clipped.
    """
    def __init__(self, alpha: float = 1.0):
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = float(alpha)
        self.coef_ = self.x_mean_ = self.y_mean_ = None

    def fit(self, x, y, *, split: str):
        if split != "train":
            raise ValueError("Readout must be fitted using train only")
        if self.coef_ is not None:
            raise RuntimeError("Readout already fitted; use a separate instance per fold")
        x, y = finite_array(x, ndim=2), finite_array(y, ndim=2)
        if len(x) != len(y):
            raise ValueError("Training sample rows must align; unpaired cells cannot be assigned fake pairs")
        self.x_mean_, self.y_mean_ = x.mean(0), y.mean(0)
        xc, yc = x - self.x_mean_, y - self.y_mean_
        if x.shape[1] <= len(x):
            self.coef_ = np.linalg.solve(xc.T @ xc + self.alpha * np.eye(x.shape[1]), xc.T @ yc)
        else:
            self.coef_ = xc.T @ np.linalg.solve(xc @ xc.T + self.alpha * np.eye(len(x)), yc)
        return self

    def predict(self, x, *, support_policy: str = "raw"):
        if self.coef_ is None:
            raise RuntimeError("Readout not fitted")
        x = finite_array(x, ndim=2)
        if x.shape[1] != len(self.x_mean_):
            raise ValueError("Readout coordinate mismatch")
        raw = (x - self.x_mean_) @ self.coef_ + self.y_mean_
        if support_policy == "raw":
            return raw
        if support_policy == "project_nonnegative":
            return np.maximum(raw, 0.0)
        raise ValueError("support_policy must be raw or project_nonnegative")


def decoder_oracle_ladder(target_cells, encode, decode):
    """Diagnostic ONLY: true target is not a legal source for prediction/selection.

    D(mean(E(Y))) and mean(D(E(Y))) can differ. These are attained diagnostics,
    not theoretical lower bounds. Reconstructed center+residual is the SAME cloud.
    """
    y = finite_array(target_cells, ndim=2)
    z = finite_array(encode(y), ndim=2)
    decoded = finite_array(decode(z), ndim=2)
    anchor = finite_array(decode(z.mean(0, keepdims=True)), ndim=2)
    if decoded.shape != y.shape or anchor.shape != (1, y.shape[1]):
        raise ValueError("Decoder changed sample count or evaluation gene panel")
    truth = y.mean(0)
    rmse = lambda pred: float(np.sqrt(np.mean((pred - truth) ** 2)))
    recombined = z.mean(0, keepdims=True) + (z - z.mean(0, keepdims=True))
    return {"target_cellwise_decode_mean_rmse": rmse(decoded.mean(0)),
            "target_center_decode_rmse": rmse(anchor[0]),
            "latent_center_residual_identity_max_error": float(np.abs(recombined - z).max()),
            "uses_true_target": True, "use_for_checkpoint_selection": False,
            "interpretation": "attained-path diagnostic, not an attainable-error lower bound"}
