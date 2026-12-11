"""Post hoc check of the algebraic role of the common RNA panel in the readout."""

import argparse
import json
from pathlib import Path

import numpy as np

from run import ContrastRidge, EndpointArchive, FOLLOWUP, RTOL, sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write JSON to a new file. Defaults to stdout.")
    args = parser.parse_args()
    evidence = FOLLOWUP / "observational/evidence"
    archive = EndpointArchive.load(evidence / "observed_summary.npz", evidence / "observed_summary.json")
    transform = evidence / "training_transform.npz"
    digest = sha256_file(transform)
    np.testing.assert_equal(digest, archive.manifest["training_transform_sha256"])
    with np.load(transform, allow_pickle=False) as data:
        basis = data["pca_basis"]
    train = archive.indices("train")
    data = archive.arrays
    x = data["target_mean"][train] - data["source_mean"][train]
    y = data["target_rna_mean"][train] - data["source_rna_mean"][train]
    weights = archive.unit_weights(train)
    weights /= weights.sum()
    scale = np.maximum(np.sqrt(weights @ (x * x)), 1e-6)
    z = x / scale
    gram = z.T @ (weights[:, None] * z)
    identity = np.eye(x.shape[1])
    np.testing.assert_allclose(y @ basis, np.log(2.) * x, rtol=1e-12, atol=1e-12)
    full_rank = int(np.linalg.matrix_rank(x, rtol=RTOL))
    np.testing.assert_equal(full_rank, x.shape[1])
    prior = json.loads((FOLLOWUP / "reproduction/candidate_observation_archive/result.json").read_text(encoding="utf-8"))
    trials = []
    for alpha in prior["alpha_grid"]:
        read = ContrastRidge(alpha).fit(x, y, sample_weights=weights).predict(identity)
        predicted_bridge = np.log(2.) * np.linalg.solve(gram + alpha * identity, gram)
        predicted_bridge = predicted_bridge * scale[None, :] / scale[:, None]
        observed_bridge = read @ basis
        np.testing.assert_allclose(observed_bridge, predicted_bridge, rtol=1e-11, atol=1e-13)
        readout_s = np.linalg.svd(read, compute_uv=False)
        rank = int(np.sum(readout_s > RTOL * readout_s[0]))
        np.testing.assert_equal(rank, full_rank)
        trials.append({
            "alpha": alpha,
            "readout_rank": rank,
            "readout_singular_min": float(readout_s[-1]),
            "readout_times_basis_singular_min": float(np.linalg.svd(observed_bridge, compute_uv=False)[-1]),
            "algebraic_bridge_max_abs_difference": float(np.abs(observed_bridge - predicted_bridge).max()),
        })
    result = {
        "status": "post_hoc_coordinate_construction_check",
        "training_transform_sha256": digest,
        "archive_sha256": archive.audit["npz_sha256"],
        "producer_sha256": sha256_file(Path(__file__)),
        "training_delta_pc_rank": full_rank,
        "training_delta_pc_singular_values": np.linalg.svd(x, compute_uv=False).tolist(),
        "standardized_weighted_gram_smallest_eigenvalue": float(np.linalg.eigvalsh(gram)[0]),
        "delta_rna_pca_identity_max_abs_difference": float(np.abs(y @ basis - np.log(2.) * x).max()),
        "trials": trials,
    }
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(text, end="")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)


if __name__ == "__main__":
    main()
