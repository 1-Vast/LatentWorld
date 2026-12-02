import numpy as np
import pytest

from src.world.provenance import audit_archive_provenance, audit_provenance, validate_manifest


def edge(split, group, source, target, **extra):
    row = dict(split=split, group_id=group, condition_id="condition", family_id="family",
               background_id="background", **extra)
    for role, name in (("source", source), ("target", target)):
        row.update({f"{role}_id": name, f"{role}_sample_id": name, f"{role}_cell_ids": [name],
                    f"{role}_dataset_id": "study"})
    return row


def test_every_occurrence_of_reused_cell_requires_the_same_trajectory_boundary():
    rows = [edge("train", "g", "a", "b", trajectory_id="tr", step_index=0),
            edge("train", "g", "b", "c", trajectory_id="tr", step_index=1),
            edge("val", "gv", "v0", "v1"), edge("test", "gt", "t0", "t1")]
    assert audit_provenance(rows, kind="endpoint")["status"] == "passed"
    for extra in (edge("train", "g", "b", "d"), edge("train", "g", "d", "b")):
        with pytest.raises(ValueError, match="same observed cells"):
            audit_provenance([extra, *rows], kind="endpoint")


def test_certified_donor_in_multiple_experiments_stays_in_one_split():
    aliases = dict(source_donor_id="local-1", source_canonical_donor_id="person-1")
    rows = [edge("train", "g1", "a", "b", **aliases), edge("train", "g2", "c", "d", **aliases),
            edge("val", "gv", "v0", "v1"), edge("test", "gt", "t0", "t1")]
    assert audit_provenance(rows, kind="endpoint")["status"] == "passed"
    keys = ("split","group_id","source_id","source_dataset_id","source_sample_id",
            "source_donor_id","source_canonical_donor_id")
    archive = {key:np.array([row.get(key,"") for row in rows]) for key in keys}
    with pytest.raises(ValueError, match="donor_identity_source"):
        audit_archive_provenance(archive)
    archive["donor_identity_source"] = np.array("study donor crosswalk")
    assert audit_archive_provenance(archive)["status"] == "passed"
    del archive["source_canonical_donor_id"]
    with pytest.raises(ValueError, match="different group_id"):
        audit_archive_provenance(archive)
    rows[-1].update(source_dataset_id="other", source_donor_id="other-1", source_canonical_donor_id="person-1")
    with pytest.raises(ValueError, match="canonical donor_id crosses splits"):
        audit_provenance(rows, kind="endpoint")


@pytest.mark.parametrize("fields", [
    {"trajectory_id": [], "step_index": 0}, {"trajectory_id": " ", "step_index": 0},
    {"trajectory_id": "p"}, {"step_index": 0}, {"trajectory_id": "p", "step_index": -1},
    {"trajectory_id": "p", "step_index": True}, {"trajectory_id": "p", "step_index": 0.5},
])
def test_manifest_validates_trajectory_fields_before_opening_inputs(fields):
    manifest = dict(kind="query", species="human", observation_unit="cell", endpoint_label="expression",
                    action_version="1", source_kind="pretreatment", feature_names=["A"],
                    inputs={"rna": dict(path="unused", dataset_id="s", gene_id_column="gene",
                                        single_sample_id="sample", input_unit="log1p_normalized",
                                        rna_only=True, all_var_genes_measured=True)},
                    rows=[dict(source={"input":"rna","sample_id":"sample","selector":{}},
                               event="natural", active=False, **fields)])
    with pytest.raises(ValueError, match="trajectory_id|step_index"):
        validate_manifest(manifest)
