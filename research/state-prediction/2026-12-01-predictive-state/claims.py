"""Verify the affine support and action-order examples with the production class."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from src.world.transition import AffinePopulationTransition


def main():
    x = np.array([[0.], [0.], [1.], [1.]])
    u = np.array([[0.], [1.], [0.], [1.]])
    affine = AffinePopulationTransition(x, u, x**2 + u)
    result = affine.rollout(np.array([2.]), np.zeros((2, 1)))
    assert result["supported_prefix"].all() and affine.rank == 3
    np.testing.assert_allclose(result["prediction"].flatten(), [2., 2.])
    transition = AffinePopulationTransition(x, u, .6 * x + 1.5 * u - .1)
    orders = []
    for start in (0., 1., 2.):
        ab = transition.rollout(np.array([start]), np.array([[1.], [0.]]))
        ba = transition.rollout(np.array([start]), np.array([[0.], [1.]]))
        orders.append(float(ab["nominal"][-1, 0] - ba["nominal"][-1, 0]))
    np.testing.assert_allclose(orders, np.full(3, (.6 - 1.) * 1.5))
    record = {"affine_fit_rank": affine.rank, "affine_fit_residual": affine.fit_residual,
              "supported_prefix": result["supported_prefix"].tolist(),
              "nominal": result["nominal"].flatten().tolist(), "quadratic_truth": [4., 16.],
              "order_contrast_three_starts": orders}
    (HERE / "claims.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
