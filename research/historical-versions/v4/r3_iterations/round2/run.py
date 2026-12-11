"""Audit fixed-readout identifiability on R3's archived Cuomo stage contrast."""

import argparse
import json
from pathlib import Path
import platform
import sys

import numpy as np


HERE = Path(__file__).resolve().parent
FOLLOWUP = HERE.parents[1] / "r3_followup"
CORE = FOLLOWUP / "candidate/LatentCellWorld_src_R3/src"
RESEARCH = FOLLOWUP / "candidate/LatentCellWorld_research_R3/research"
sys.path[:0] = [str(CORE), str(RESEARCH)]

from lcw_mechanism.world.identifiability import residual_rank_certificate
from lcw_mechanism.world.resources import sha256_file
from lcw_research.archive import EndpointArchive
from lcw_research.baselines import ContrastRidge
from lcw_research.run_archive import macro_rmse
from lcw_research.susceptibility import build_design


RTOL = 1e-8


def project_blocks(design, readout):
    """Readout is K by G. Each consecutive K-row population block maps to G rows."""
    blocks = design.reshape(-1, readout.shape[0], design.shape[1])
    return (readout.T @ blocks).reshape(-1, design.shape[1])


def spectrum(design, nuisance):
    cert = residual_rank_certificate(design, nuisance, rtol=RTOL)
    return {
        "shape": list(design.shape),
        "nuisance_rank": cert["nuisance_rank"],
        "residual_rank": cert["residual_rank"],
        "residual_singular_values": cert["residual_singular_values"],
        "condition_full_columns": cert["residual_condition_number"],
        "absolute_cutoff": cert["absolute_cutoff"],
    }


def selected_readout(archive, prior):
    data = archive.arrays
    train, val = archive.indices("train"), archive.indices("validation")
    weights = archive.unit_weights(train)
    weights /= weights.sum()
    val_units = [archive.manifest["records"][i]["unit_id"] for i in val]
    train_delta = data["target_mean"][train] - data["source_mean"][train]
    train_rna_delta = data["target_rna_mean"][train] - data["source_rna_mean"][train]
    val_delta = data["target_mean"][val] - data["source_mean"][val]
    models, scores = [], []
    for alpha in prior["alpha_grid"]:
        model = ContrastRidge(alpha).fit(train_delta, train_rna_delta, sample_weights=weights)
        pred = data["source_rna_mean"][val] + model.predict(val_delta)
        scores.append(macro_rmse(pred, data["target_rna_mean"][val], val_units))
        models.append(model)
    selected = int(np.argmin(scores))
    archived = next(s for s in prior["selection"] if s["arm"] == "target_delta_readout_diagnostic")
    np.testing.assert_equal(selected, archived["grid_index"])
    np.testing.assert_allclose(scores[selected], archived["validation_rmse"], rtol=1e-12)
    model = models[selected]
    readout = model.predict(np.eye(train_delta.shape[1]))
    np.testing.assert_allclose(val_delta @ readout, model.predict(val_delta), rtol=1e-12, atol=1e-12)
    singular = np.linalg.svd(readout, compute_uv=False)
    return readout, {
        "selection": "train-fitted Ridge, archived validation true-delta criterion",
        "grid": prior["alpha_grid"],
        "validation_rmse": scores,
        "selected_grid_index": selected,
        "selected_alpha": model.alpha,
        "archived_validation_rmse": archived["validation_rmse"],
        "shape_input_by_output": list(readout.shape),
        "singular_values": singular.tolist(),
        "rank": int(np.sum(singular > RTOL * singular[0])),
    }


def abstract_checks():
    time = np.arange(1.0, 5.0)
    direct = np.tile(np.eye(2), (len(time), 1))
    readout = np.array([[1., 2.], [-1., -2.]])
    designs = {
        "proportional_covariances": np.vstack([t * np.eye(2) for t in time]),
        "distinct_covariance_profiles": np.vstack([np.diag([t, t**2]) for t in time]),
    }
    result = {"readout": readout.tolist(), "readout_rank": int(np.linalg.matrix_rank(readout))}
    for name, design in designs.items():
        projected = project_blocks(design, readout)
        expression = spectrum(projected, project_blocks(direct, readout))
        latent = spectrum(design, direct)
        np.testing.assert_equal(latent["residual_rank"], 2)
        expected = 1 if name == "proportional_covariances" else 2
        np.testing.assert_equal(expression["residual_rank"], expected)
        result[name] = {"latent": latent, "expression": expression}
    witness = np.ones(2)
    changes = designs["proportional_covariances"] @ witness
    result["rank_collapse_witness"] = {
        "coefficient_change": witness.tolist(),
        "latent_change_norm": float(np.linalg.norm(changes)),
        "expression_change_norm": float(np.linalg.norm(changes.reshape(-1, 2) @ readout)),
    }
    np.testing.assert_equal(result["rank_collapse_witness"]["expression_change_norm"], 0.)
    aliases = []
    for factor in (1., 1e-10, 1e10):
        background = np.column_stack([np.ones(len(time)), factor * time])
        cert = spectrum((1 + time)[:, None], background)
        np.testing.assert_equal((cert["nuisance_rank"], cert["residual_rank"]), (2, 0))
        aliases.append({"time_column_factor": factor, **cert})
    result["fully_aliased_nuisance"] = aliases
    return result


def cuomo_checks(archive, prior):
    readout, summary = selected_readout(archive, prior)
    train = archive.indices("train")
    q = archive.contrasts[train]
    cov = archive.arrays["source_covariance"][train]
    np.testing.assert_array_equal(q, np.ones((len(train), 1)))
    if "contexts" in archive.arrays or "spatial_cross" in archive.arrays:
        raise ValueError("The independent centered formula applies to the single-stage direct background")
    nuisance, design, _ = build_design(cov, q)
    latent = spectrum(design, nuisance)
    archived = prior["rank_certificates"]["full_source_covariance"]
    np.testing.assert_allclose(latent["residual_singular_values"], archived["residual_singular_values"], rtol=1e-12)
    projected = project_blocks(design, readout)
    background = project_blocks(nuisance, readout)
    expression = spectrum(projected, background)

    # For q=1, every direct term is constant across populations. The least-squares
    # fitted nuisance block equals R^T mean(Sigma), including rank-deficient R.
    centered = np.vstack([readout.T @ (s - cov.mean(axis=0)) for s in cov])
    centered_singular = np.linalg.svd(centered, compute_uv=False)
    residual_singular = np.array(expression["residual_singular_values"])
    np.testing.assert_allclose(centered_singular, residual_singular, rtol=1e-11)
    joint = np.column_stack((background, projected))
    joint_rank = int(np.linalg.matrix_rank(joint, rtol=RTOL))
    background_rank = int(np.linalg.matrix_rank(background, rtol=RTOL))
    np.testing.assert_equal(joint_rank - background_rank, expression["residual_rank"])

    factors = np.geomspace(1e-10, 1e10, background.shape[1])
    changed_units = spectrum(projected, background * factors)
    np.testing.assert_equal(changed_units["nuisance_rank"], expression["nuisance_rank"])
    np.testing.assert_equal(changed_units["residual_rank"], expression["residual_rank"])
    np.testing.assert_allclose(changed_units["residual_singular_values"], residual_singular, rtol=1e-11)
    units = {archive.manifest["records"][i]["unit_id"] for i in train}
    return {
        "training_populations": len(train),
        "training_components": len(units),
        "observed_training_contrasts": int(np.linalg.matrix_rank(q)),
        "reference_semantics": archive.manifest["reference_semantics"],
        "readout": summary,
        "latent": latent,
        "expression": expression,
        "independent_checks": {
            "centered_singular_values": centered_singular.tolist(),
            "centered_spectrum_max_abs_difference": float(np.max(np.abs(centered_singular - residual_singular))),
            "joint_rank": joint_rank,
            "background_rank": background_rank,
            "mechanism_rank_increment": joint_rank - background_rank,
            "nuisance_column_factors": factors.tolist(),
            "rescaled_nuisance_rank": changed_units["nuisance_rank"],
            "rescaled_residual_rank": changed_units["residual_rank"],
            "rescaled_spectrum_max_abs_difference": float(np.max(np.abs(changed_units["residual_singular_values"] - residual_singular))),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Write JSON to a new file. Defaults to stdout.")
    args = parser.parse_args()
    evidence = FOLLOWUP / "observational/evidence"
    prior_path = FOLLOWUP / "reproduction/candidate_observation_archive/result.json"
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    archive = EndpointArchive.load(evidence / "observed_summary.npz", evidence / "observed_summary.json")
    np.testing.assert_equal(archive.audit["npz_sha256"], prior["data_audit"]["npz_sha256"])
    np.testing.assert_equal(archive.audit["manifest_sha256"], prior["data_audit"]["manifest_sha256"])
    sources = [CORE / "lcw_mechanism/world/identifiability.py", RESEARCH / "lcw_research/baselines.py",
               RESEARCH / "lcw_research/susceptibility.py", RESEARCH / "lcw_research/run_archive.py", prior_path]
    result = {
        "round": 2,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "rtol": RTOL,
        "protocol_sha256": sha256_file(HERE / "protocol.md"),
        "producer_sha256": sha256_file(Path(__file__)),
        "archive_sha256": archive.audit["npz_sha256"],
        "manifest_sha256": archive.audit["manifest_sha256"],
        "input_source_sha256": {p.relative_to(FOLLOWUP).as_posix(): sha256_file(p) for p in sources},
        "abstract": abstract_checks(),
        "cuomo": cuomo_checks(archive, prior),
    }
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out is None:
        print(text, end="")
    else:
        with args.out.open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(text)


if __name__ == "__main__":
    main()
