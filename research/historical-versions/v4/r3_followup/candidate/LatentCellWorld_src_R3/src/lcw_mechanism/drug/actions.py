from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from ..world.state import finite_array, _readonly


@dataclass(frozen=True)
class ActionFeatures:
    """Frozen external action features, not treated endpoint measurements.

    Targets/pathways/chemistry may be incomplete: known-mask equality is required
    for a contrast. Unknown targets are not known negatives. Background remains
    a separate context input. Identity-only features cannot predict unseen drugs.
    """
    values: np.ndarray
    names: tuple[str, ...]
    known: np.ndarray
    provenance: str
    action_id: str

    def __post_init__(self):
        x = finite_array(self.values, ndim=1, name="action values")
        k = np.asarray(self.known)
        if k.dtype != bool or k.shape != x.shape or len(self.names) != len(x):
            raise ValueError("Action names, values and boolean known mask must align")
        if len(set(self.names)) != len(self.names) or not self.provenance or not self.action_id:
            raise ValueError("Record unique feature names, provenance and action identity")
        object.__setattr__(self, "values", _readonly(x))
        object.__setattr__(self, "known", _readonly(k))
        object.__setattr__(self, "names", tuple(self.names))

    def contrast(self, reference: "ActionFeatures"):
        if self.names != reference.names or self.provenance != reference.provenance:
            raise ValueError("Action encodings were not defined in the same coordinates")
        if not np.array_equal(self.known, reference.known) or not self.known.all():
            raise ValueError("Resolve/drop unknown features using a TRAIN-frozen policy before contrast")
        return self.values - reference.values


_DOSE_TO_MOLAR = {"M": 1.0, "mM": 1e-3, "uM": 1e-6, "µM": 1e-6, "μM": 1e-6, "nM": 1e-9, "pM": 1e-12}


def dose_feature(value: float, unit: str, *, reference_scale_molar: float):
    """Dimensionless log1p(dose/s); s is predeclared or fitted on TRAIN only.

    This is a dose feature, not receptor occupancy, potency or a time variable.
    Vehicle is encoded by dose=0, never by log(0) or a negative sentinel.
    """
    if unit not in _DOSE_TO_MOLAR or not np.isfinite(value) or value < 0:
        raise ValueError("A known concentration unit and nonnegative dose are required")
    if not np.isfinite(reference_scale_molar) or reference_scale_molar <= 0:
        raise ValueError("reference_scale_molar must be positive")
    return float(np.log1p(value * _DOSE_TO_MOLAR[unit] / reference_scale_molar))
