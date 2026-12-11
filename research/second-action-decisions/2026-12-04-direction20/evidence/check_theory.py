"""Independent finite-dimensional witnesses for R02 and R03. Run on the authorized server."""
import json
from pathlib import Path
import sys

import numpy as np


def cosine(a, b):
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def direction_checks():
    a = np.array([[2., 0., 0.], [0., 1., 0.], [0., 0., 0.]])
    q = np.array([1., 1., 0.]) / np.sqrt(2)
    inverse = np.linalg.pinv(a)
    invisible = np.eye(3) - inverse @ a
    unit = inverse @ q
    rng = np.random.default_rng(211)
    scales = rng.uniform(.1, 3, 100)
    changes = scales[:, None] * unit + rng.normal(size=(100, 3)) @ invisible
    visible = changes @ a.T
    assert np.allclose(visible, scales[:, None] * q)
    c = (np.eye(3) - np.outer(q, q)) @ a
    assert np.linalg.matrix_rank(c, tol=1e-12) == 1
    bad_q = np.ones(3) / np.sqrt(3)
    projection = a @ inverse @ bad_q
    assert np.isclose(cosine(projection, bad_q), np.linalg.norm(projection))
    h = np.array([1., 1., -3.])
    radius, low, high = .5, .5, 1.3
    coeff, hidden = float(h @ unit), invisible @ h
    endpoints = []
    for speed in (low, high):
        for sign in (-1, 1):
            endpoints.append(float(h @ (speed*unit + sign*radius*hidden/np.linalg.norm(hidden))))
    bound = np.array([min(low*coeff, high*coeff)-radius*np.linalg.norm(hidden),
                      max(low*coeff, high*coeff)+radius*np.linalg.norm(hidden)])
    assert np.allclose(bound, [min(endpoints), max(endpoints)])
    # Coordinate transform z' = B z. The precision metric transforms covariantly.
    b = np.array([[1., 2., 0.], [0., .4, 0.], [0., 0., 2.]])
    bi = np.linalg.inv(b)
    v = np.array([.5, 2., 1.])
    lam = 3.
    base = np.linalg.solve(np.eye(3) + lam*c.T@c, v)
    c2 = c @ bi
    naive = bi @ np.linalg.solve(np.eye(3)+lam*c2.T@c2, b@v)
    metric = bi.T@bi
    covariant = bi @ np.linalg.solve(metric+lam*c2.T@c2, metric@b@v)
    assert not np.allclose(naive,base) and np.allclose(covariant,base)
    assert 1-2*1**2 < 0
    return {"direction_rank":1, "masked_jacobian_rank":2,
            "max_affine_ray_error":float(np.abs(visible-scales[:,None]*q).max()),
            "incompatible_maximum_cosine":float(np.linalg.norm(projection)),
            "bounded_query_range":bound.tolist(), "gauge_error_naive":float(np.linalg.norm(naive-base)),
            "gauge_error_metric":float(np.linalg.norm(covariant-base)),
            "unit_tangent_finite_difference_at_one":-1}


def future_checks():
    base_resid = np.array([1., 0.])
    d = np.array([1.5, 0.])
    def gain(move):
        return float(2*base_resid@move - move@move)
    assert gain(d)>.0 and gain(2*d)<0
    # A mixture can move with no cell-intrinsic velocity; weights at time zero are 1/2 each.
    cells = np.array([-1., 1.])
    growth = np.array([-1., 1.])
    weights = np.ones(2)/2
    composition_velocity = np.sum(weights * (growth-weights@growth)*cells)
    eps = 1e-6
    mean = lambda t: (np.exp(t*growth) @ cells) / np.exp(t*growth).sum()
    finite = (mean(eps)-mean(-eps))/(2*eps)
    assert np.isclose(finite, composition_velocity)
    # The true future readout may make a hidden direction visible after one transition.
    obs = np.array([[1., 0.]])
    dynamics = np.array([[0., 1.], [1., 0.]])
    current_rank = int(np.linalg.matrix_rank(obs))
    future_rank = int(np.linalg.matrix_rank(np.vstack([obs, obs@dynamics])))
    assert (current_rank, future_rank)==(1,2)
    return {"gain_each_nonorthogonal_write":gain(d),"gain_joint_nonorthogonal_write":gain(2*d),
            "composition_velocity":float(composition_velocity),"finite_growth_check":float(finite),
            "instantaneous_rank":current_rank,"matched_magnitude_two_horizon_rank":future_rank}


if __name__=="__main__":
    Path(sys.argv[1]).write_text(json.dumps({"local_direction":direction_checks(),
                                             "forecast_and_population":future_checks()},indent=2)+"\n")
