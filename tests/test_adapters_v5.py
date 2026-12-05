"""Small real-format fixtures: data semantics, not a biological benchmark."""
import copy
import json
from pathlib import Path
import numpy as np
import pytest

anndata = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")
sp = pytest.importorskip("scipy.sparse")

from src.world.adapters import prepare_archive, parse_tahoe_row, parse_tahoe_dose, dose_to_um
from src.world.provenance import validate_manifest, audit_archive_provenance
from src.world.data import Archive


@pytest.fixture
def fixture_manifest(tmp_path):
    values, obs = [], []
    for i, split in enumerate(("train", "val", "test")):
        for label, counts in (("ctrl", [[10, 0, 0, 90], [5, 5, 0, 90]]),
                              ("treated", [[20, 0, 5, 75], [25, 0, 0, 75], [10, 10, 0, 80]])):
            for j, x in enumerate(counts):
                values.append(x)
                obs.append({"sample": f"{split}_{label}", "donor": f"donor_{i}",
                            "section": f"section_{i}", "label": label,
                            "cell_id": f"{split}_{label}_{j}"})
    obs = pd.DataFrame(obs).set_index("cell_id")
    var = pd.DataFrame({"ensembl": ["ENSG1", "ENSG2", "ENSG3", "ENSG4"]}, index=["g1", "g2", "g3", "g4"])
    adata = anndata.AnnData(sp.csr_matrix(np.asarray(values, dtype=np.float32)), obs=obs, var=var)
    adata.obsm["spatial"] = np.stack([np.arange(len(obs)), np.zeros(len(obs))], 1).astype(np.float32)
    adata.obsm["protein"] = np.ones((len(obs), 2), dtype=np.float32)
    path = tmp_path / "fixture.h5ad"
    adata.write_h5ad(path)
    manifest = {"kind": "endpoint", "observation_unit": "cell", "species": "Homo sapiens",
                "feature_names": ["ENSG1", "ENSG3", "ENSG_UNMEASURED"],
                "normalization_target_sum": 10000., "max_cells": 32,
                "source_kind": "contemporaneous_control", "endpoint_label": "fixture_24h",
                "dose_unit": "uM",
                "protocol": "cold_condition", "action_version": "fixture-v1",
                "action_schema": {"structure": ["f1", "f2"]},
                "inputs": {"rna": {"path": str(path), "dataset_id": "fixture_study",
                                    "gene_id_column": "ensembl", "input_unit": "raw_counts",
                                    "rna_only": True, "full_measured_rna": True,
                                    "all_var_genes_measured": True, "sample_id_column": "sample",
                                    "donor_id_column": "donor", "section_id_column": "section"}}, "rows": []}
    for i, split in enumerate(("train", "val", "test")):
        manifest["rows"].append({"split": split, "group_id": f"group_{i}",
                                 "source_id": f"pop_ctrl_{i}", "target_id": f"pop_treated_{i}",
                                 "condition_id": f"drug_{i}", "family_id": f"family_{i}",
                                 "background_id": f"background_{i}", "active": True,
                                 "dose": {"value": 100, "unit": "nM"},
                                 "action": {"structure": {"values": [i + 1, 0], "mask": [True, True]}},
                                 "source": {"input": "rna", "sample_id": f"{split}_ctrl",
                                            "donor_id": f"donor_{i}", "section_id": f"section_{i}",
                                            "selector": {"sample": f"{split}_ctrl"}},
                                 "target": {"input": "rna", "sample_id": f"{split}_treated",
                                            "donor_id": f"donor_{i}", "section_id": f"section_{i}",
                                            "selector": {"sample": f"{split}_treated"}}})
    return manifest, path


def test_evaluation_strata_are_preserved_as_endpoint_metadata(fixture_manifest,tmp_path):
    manifest, _ = fixture_manifest
    manifest["rows"][0].update(evaluation_plate_id="plate-one", evaluation_arm_id="observed arm")
    archive = tmp_path / "plate.npz"
    prepare_archive(manifest, archive)
    with np.load(archive) as data:
        assert data["evaluation_plate_id"].tolist() == ["plate-one", "", ""]
        assert data["evaluation_arm_id"].tolist() == ["observed arm", "", ""]
    del manifest["rows"][0]["evaluation_plate_id"]
    with pytest.raises(ValueError, match="explicit evaluation_plate_id"):
        prepare_archive(manifest, tmp_path / "missing_plate.npz")


def test_static_unpaired_stratum_manifest(fixture_manifest,tmp_path):
    manifest,_=fixture_manifest
    manifest=dict(manifest,kind="static",protocol="group",group_aux_names=["peak1","peak2"])
    rows=[]
    for i,original in enumerate(manifest["rows"]):
        row={k:original[k] for k in ("split","group_id","source_id","source")}
        row["source_stratum"]=f"window{i}"
        if i<2:
            row["group_aux"]={"source_id":f"ATAC_lib_{i}","stratum":f"window{i}","mean":[float(i),None]}
        rows.append(row)
    manifest["rows"]=rows
    path=tmp_path/"marginals.npz"
    prepare_archive(manifest,path)
    a=Archive(path,"static")
    assert a.paired_dim==0 and a.group_aux_dim==2
    assert a.data["group_aux_mask"].tolist()==[[True,False],[True,False],[False,False]]
    assert a.data["group_aux_source_id"].tolist()==["ATAC_lib_0","ATAC_lib_1",""]


def test_h5ad_endpoint_full_library_denominator_and_masks(fixture_manifest, tmp_path):
    manifest, _ = fixture_manifest
    receipt = prepare_archive(manifest, tmp_path / "endpoint.npz")
    archive = Archive(receipt["archive_path"], "endpoint")
    # Selected ENSG1=10 of 100 measured counts, not 10 of selected 10 counts.
    assert archive.data["source_x"][0, 0, 0] == pytest.approx(np.log1p(1000.))
    assert archive.data["source_x"][0, 0, 1] == 0.0  # measured zero
    assert not archive.data["source_observed"][0, 2]
    assert np.isnan(archive.data["source_x"][0, 0, 2])  # unmeasured, not an observed zero
    assert archive.data["source_x"].shape[1] == 2
    assert archive.data["target_x"].shape[1] == 3
    assert "paired_x" not in archive.data
    assert archive.data["intensity"][0] == pytest.approx(0.1)
    assert archive.schema()["normalization_target_sum"] == 10000.
    assert receipt["provenance_audit"]["status"] == "passed"
    assert json.loads(Path(receipt["sidecar_path"]).read_text())["records"][0]["source_sample_id"] == "train_ctrl"
    with pytest.raises(FileExistsError):
        prepare_archive(manifest, tmp_path / "endpoint.npz")


def test_directory_archive_and_true_paired_obsm(fixture_manifest, tmp_path):
    manifest, _ = fixture_manifest
    manifest["inputs"]["rna"]["paired"] = {"obsm_key": "protein", "same_cell": True, "feature_names": ["CD3", "CD4"]}
    receipt = prepare_archive(manifest, tmp_path / "npy_archive")
    archive = Archive(receipt["archive_path"], "endpoint")
    assert isinstance(archive.data["source_x"], np.memmap)
    assert archive.paired_dim == 2
    assert archive.data["paired_mask"].all()


def test_cold_vehicle_semantics_allowed_but_samples_still_disjoint(fixture_manifest, tmp_path):
    manifest, _ = fixture_manifest
    for row in manifest["rows"]:
        row.update(active=False, condition_id="vehicle", family_id="vehicle", intensity=0.)
        row.pop("dose")
    validate_manifest(manifest)
    prepare_archive(manifest, tmp_path / "null_controls.npz")
    bad = copy.deepcopy(manifest)
    bad["rows"][2]["source"] = copy.deepcopy(bad["rows"][0]["source"])
    bad["rows"][2]["source_id"] = "renaming_does_not_create_independence"
    with pytest.raises(ValueError, match="crosses splits"):
        validate_manifest(bad)


def test_h5ad_selector_must_match_original_sample_id(fixture_manifest, tmp_path):
    manifest, _ = fixture_manifest
    manifest["rows"][0]["source"]["sample_id"] = "invented"
    with pytest.raises(ValueError, match="disagrees"):
        prepare_archive(manifest, tmp_path / "bad.npz")


def test_donor_cross_split_and_duplicate_cell_rejected(fixture_manifest, tmp_path):
    manifest, _ = fixture_manifest
    bad = copy.deepcopy(manifest)
    bad["rows"][2]["source"]["donor_id"] = "donor_0"
    with pytest.raises(ValueError, match="donor_id crosses splits"):
        validate_manifest(bad)
    bad = copy.deepcopy(manifest)
    bad["rows"][0]["source"].pop("selector")
    bad["rows"][0]["source"]["cell_ids"] = ["train_ctrl_0", "train_ctrl_0"]
    with pytest.raises(ValueError, match="duplicate cell"):
        prepare_archive(bad, tmp_path / "bad.npz")


def test_no_fake_longitudinal_pair(fixture_manifest, tmp_path):
    manifest, _ = fixture_manifest
    manifest["rows"][0]["target"] = copy.deepcopy(manifest["rows"][0]["source"])
    with pytest.raises(ValueError, match="same observed cells"):
        prepare_archive(manifest, tmp_path / "bad.npz")


def test_static_spatial_patch_cannot_be_randomly_truncated(fixture_manifest, tmp_path):
    manifest, _ = fixture_manifest
    manifest["kind"] = "static"
    manifest["observation_unit"] = "spot"
    manifest["inputs"]["rna"]["coordinates"] = {"obsm_key": "spatial", "unit": "micrometer"}
    for row in manifest["rows"]:
        for field in ("target", "active", "dose", "action"):
            row.pop(field)
        row["source"]["complete_spatial_patch"] = True
    manifest["max_cells"] = 1
    with pytest.raises(ValueError, match="spatial patch exceeds"):
        prepare_archive(manifest, tmp_path / "bad.npz")
    manifest["max_cells"] = 2
    receipt = prepare_archive(manifest, tmp_path / "spatial.npz")
    archive = Archive(receipt["archive_path"], "static")
    assert archive.observation_unit == "spot"
    assert archive.data["coordinate_unit"].item() == "micrometer"
    assert archive.data["coord_valid"].all()


def test_unknown_spatial_units_rejected(fixture_manifest):
    manifest, _ = fixture_manifest
    manifest["inputs"]["rna"]["coordinates"] = {"obsm_key": "spatial", "unit": "unknown"}
    with pytest.raises(ValueError, match="known coordinate unit"):
        validate_manifest(manifest)


def test_train_only_gene_selection(fixture_manifest, tmp_path):
    manifest, path = fixture_manifest
    manifest.pop("feature_names")
    manifest["feature_selection"] = {"method": "train_variance", "n_genes": 2}
    first = prepare_archive(manifest, tmp_path / "first.npz")
    adata = anndata.read_h5ad(path)
    changed = adata.X.toarray()
    # Both target labels and all held-out source expression change arbitrarily.
    mask = ~adata.obs["sample"].eq("train_ctrl").to_numpy()
    changed[mask] = np.array([1, 1, 900000, 1])
    adata.X = sp.csr_matrix(changed)
    adata.write_h5ad(path)
    second = prepare_archive(manifest, tmp_path / "second.npz")
    assert first["feature_names"] == second["feature_names"]


def test_query_archive_has_no_future(fixture_manifest, tmp_path):
    manifest, _ = fixture_manifest
    manifest["kind"] = "query"
    for i, row in enumerate(manifest["rows"]):
        for key in ("target", "target_id", "split", "group_id"):
            row.pop(key)
        row["query_id"] = f"query_{i}"
    receipt = prepare_archive(manifest, tmp_path / "query.npz")
    archive = Archive(receipt["archive_path"], "query")
    assert not any(k.startswith("target_") for k in archive.data)
    assert archive.data["background_id"].tolist() == ["background_0", "background_1", "background_2"]
    assert archive.data["dataset_id"].tolist() == ["fixture_study"] * 3
    assert archive.data["source_sample_id"].tolist() == ["train_ctrl", "val_ctrl", "test_ctrl"]
    assert archive.data["source_id"].tolist() == [r["source_id"] for r in manifest["rows"]]


def test_candidate_repeats_share_identical_source_sampling(fixture_manifest, tmp_path):
    from src.tasks.drug_screening import _rank_groups
    manifest, _ = fixture_manifest
    source = copy.deepcopy(manifest["rows"][0]["source"])
    manifest.update(kind="query", max_cells=1, seed=7)
    for i, row in enumerate(manifest["rows"]):
        for key in ("target", "target_id", "split", "group_id"):
            row.pop(key)
        row.update(source=copy.deepcopy(source), source_id="same_population", background_id="same_background",
                   query_id=f"candidate_{i}")
    receipt = prepare_archive(manifest, tmp_path / "candidate_query.npz")
    archive = Archive(receipt["archive_path"], "query")
    np.testing.assert_equal(archive.data["source_x"][0], archive.data["source_x"][1])
    np.testing.assert_equal(archive.data["source_x"][0], archive.data["source_x"][2])
    assert len(set(_rank_groups(archive))) == 1
    ids = [r["source_cell_ids"] for r in json.loads(Path(receipt["sidecar_path"]).read_text())["records"]]
    assert ids[0] == ids[1] == ids[2]
    manifest["rows"].reverse()
    reordered = prepare_archive(manifest, tmp_path / "reordered.npz")
    other = Archive(reordered["archive_path"], "query")
    np.testing.assert_equal(archive.data["source_x"], other.data["source_x"])


def test_fixed_program_file_and_missing_paired_schema(fixture_manifest, tmp_path):
    manifest, _ = fixture_manifest
    manifest["paired_names"] = ["ADT_A", "ADT_B"]
    program_path = tmp_path / "programs.npz"
    np.savez(program_path, program_matrix=np.asarray([[1., 0.], [0., 1.], [0., 0.]], np.float32),
             program_names=np.asarray(["P1", "P2"]), program_source=np.asarray("predefined_fixture"),
             feature_names=np.asarray(manifest["feature_names"]))
    manifest["program_file"] = str(program_path)
    receipt = prepare_archive(manifest, tmp_path / "program_endpoint.npz")
    archive = Archive(receipt["archive_path"], "endpoint")
    assert archive.schema()["program_signature"]
    assert archive.data["paired_x"].shape[-1] == 2
    assert not archive.data["paired_mask"].any()
    manifest["feature_names"] = list(reversed(manifest["feature_names"]))
    with pytest.raises(ValueError, match="gene order"):
        prepare_archive(manifest, tmp_path / "program_bad.npz")


def test_spatial_target_kept_out_of_source_fields(fixture_manifest, tmp_path):
    manifest, _ = fixture_manifest
    manifest["inputs"]["rna"]["coordinates"] = {"obsm_key": "spatial", "unit": "micrometer"}
    for row in manifest["rows"]:
        row["source"]["complete_spatial_patch"] = row["target"]["complete_spatial_patch"] = True
    receipt = prepare_archive(manifest, tmp_path / "spatial_endpoint.npz")
    archive = Archive(receipt["archive_path"], "endpoint")
    assert archive.data["coords"].shape[1] == 2
    assert archive.data["target_coords"].shape[1] == 3


def test_prenormalized_units_must_be_explicit_and_match(fixture_manifest, tmp_path):
    manifest, path = fixture_manifest
    adata = anndata.read_h5ad(path)
    counts = adata.X.toarray()
    adata.X = sp.csr_matrix(np.log1p(counts / counts.sum(1, keepdims=True) * 10000.))
    adata.write_h5ad(path)
    manifest["inputs"]["rna"]["input_unit"] = "log1p_normalized"
    with pytest.raises(ValueError, match="pre-normalized"):
        prepare_archive(manifest, tmp_path / "no_units.npz")
    manifest["inputs"]["rna"]["normalization_target_sum"] = 10000.
    manifest["inputs"]["rna"]["normalization_denominator"] = "all_measured_rna"
    receipt = prepare_archive(manifest, tmp_path / "normalized.npz")
    assert Archive(receipt["archive_path"], "endpoint").data["source_x"][0, 0, 0] == pytest.approx(np.log1p(1000.))


def test_tahoe_cls_sparse_zeros_and_dose_parser():
    row = {"genes": [1, 5, 7], "expressions": [-2, 10, 90], "drug": "D",
           "sample": "s", "BARCODE_SUB_LIB_ID": "cell_1", "cell_line_id": "line_1", "plate": "plate1"}
    metadata = {"s": {"sample": "s", "plate": "plate1", "drug": "D", "replicate_id": "rep1",
                       "drugname_drugconc": "[('D',100,'nM')]"}}
    parsed = parse_tahoe_row(row, {5: "E1", 6: "E2", 7: "E3"}, ["E1", "E2", "E3"],
                             sample_metadata=metadata, selected_genes=["E1", "E2", "UNMEASURED"])
    np.testing.assert_array_equal(parsed["observed"], [True, True, False])
    assert parsed["x"][1] == 0 and np.isnan(parsed["x"][2])
    assert parsed["raw_library_size"] == 100
    assert parsed["dose_um"] == pytest.approx(0.1)
    assert parsed["metadata"]["replicate_id"] == "rep1"
    assert parsed["metadata"]["plate"] == "plate1"
    with pytest.raises(ValueError, match="literal"):
        parse_tahoe_dose("__import__('os').system('false')")
    with pytest.raises(ValueError, match="combinations"):
        parse_tahoe_dose("[('A', 1, 'uM'), ('B', 2, 'uM')]")
    assert dose_to_um(1, "µM") == 1
    assert dose_to_um(1, "mM") == 1000
    assert dose_to_um(1, "M") == 1e6
    with pytest.raises(ValueError, match="unit"):
        dose_to_um(10, "mg/mL")


def test_tahoe_negative_counts_and_unknown_gene_rejected():
    row = {"genes": [1, 5], "expressions": [-2, -1]}
    with pytest.raises(ValueError, match="raw count"):
        parse_tahoe_row(row, {5: "E1"}, ["E1"])
    row["expressions"][1] = 1
    with pytest.raises(ValueError, match="unknown Tahoe"):
        parse_tahoe_row(row, {}, ["E1"])


def test_chemistry_identity_missing_targets_and_invalid_smiles():
    pytest.importorskip("rdkit")
    from src.world.action import featurize_compounds, canonicalize_smiles
    assert canonicalize_smiles("CCO")["compound_id"] == canonicalize_smiles("OCC")["compound_id"]
    assert canonicalize_smiles("CCO")["family_id"] == canonicalize_smiles("CCC")["family_id"] == "murcko:acyclic"
    arrays = featurize_compounds([
        {"smiles": "CCO", "targets": ["T1"]},
        {"smiles": "c1ccccc1", "targets": ["T2"], "known_absent_targets": ["T1"]},
        {"active": False}], n_bits=32, target_vocabulary=["T1", "T2", "T3"])
    np.testing.assert_array_equal(arrays["action_targets_mask"][0], [True, False, False])
    assert arrays["action_targets_mask"][1, 0] and arrays["action_targets_x"][1, 0] == 0
    assert not arrays["action_structure_mask"][2].any()
    assert arrays["action_structure_x"].shape == (3, 32)
    assert "rdkit=" in arrays["action_version"].item()
    with pytest.raises(ValueError, match="invalid SMILES"):
        featurize_compounds([{"smiles": "this is not chemistry"}], n_bits=32)
    with pytest.raises(ValueError, match="boolean"):
        featurize_compounds([{"smiles": "CCO", "active": "false"}], n_bits=32)


def test_archive_provenance_marks_legacy_without_claiming_physical_independence():
    report = audit_archive_provenance({"split": np.asarray(["train", "val", "test"])})
    assert report["status"] == "legacy_unverified_physical_identity"
