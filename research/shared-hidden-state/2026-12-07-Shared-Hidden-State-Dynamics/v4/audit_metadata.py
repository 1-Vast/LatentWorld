"""Build the LW-STATE-006 manifests from local study metadata."""

import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import h5py


HERE = Path(__file__).resolve().parent
FROZEN = "../v1/evidence/split_manifest.json"
PREVIOUS = "../v3/evidence/data_admission.tsv"
PROXY = "evidence/natural/run.json"
SCI_SOURCE = "../../../datatset/sci-Plex3/srivatsan_2020_sciplex3.h5ad"
FROZEN_HASH = "334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17"

ADMISSION_COLUMNS = (
    "source", "record_id", "record_kind", "contract", "status", "role", "background",
    "donor_or_cell_line", "culture_or_plate", "component", "reference_group",
    "sample_ids", "hours", "condition", "dose_nM", "replicate", "cells", "evidence",
)
SUPPORT_COLUMNS = (
    "contract", "source", "role", "background", "condition", "dose_nM",
    "start_hours", "sample_window_hours", "second_elapsed_hours", "observations",
    "trajectories_or_reference_groups", "component_or_cell_line_count",
    "replicate_labels", "strict_exchange_eligible", "evidence",
)


def read_tsv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, delimiter="\t"))


def write_tsv(name, columns, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, columns, delimiter="\t", lineterminator="\n", restval="NA")
        writer.writeheader()
        writer.writerows(rows)


def write_json(name, value):
    (HERE / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def study_summary(source, contract, status, evidence, role="unassigned"):
    return dict(source=source, record_id=f"{source}/summary", record_kind="source",
                contract=contract, status=status, role=role, evidence=evidence)


def natural_metadata(admission, coverage):
    frozen_bytes = (HERE / FROZEN).read_bytes()
    assert hashlib.sha256(frozen_bytes).hexdigest() == FROZEN_HASH
    frozen = json.loads(frozen_bytes)
    populations = {row["population"]: row for row in frozen["populations"]}
    edges = frozen["edges"]
    ending = {(row["trajectory_id"], row["target_id"]): row for row in edges}
    role_edges = defaultdict(list)
    role_windows = defaultdict(list)
    component_role = {}
    schedules = defaultdict(list)
    for edge in edges:
        role = edge["role"]
        family = edge["background_id"]
        component = edge["component"]
        edge_id = edge["edge_index"]
        role_edges[role].append(edge_id)
        assert component_role.setdefault(component, role) == role
        predecessor = ending.get((edge["trajectory_id"], edge["source_id"]))
        # The second edge ID identifies the two-edge window in the original reader.
        records = [("D2", [edge])]
        if predecessor is not None:
            assert predecessor["role"] == role and predecessor["component"] == component
            role_windows[role].append(edge_id)
            records.append(("D3", [predecessor, edge]))
        for contract, legs in records:
            first = legs[0]
            start = first["source_time_hours"]
            elapsed = first["elapsed_hours"]
            second = edge["elapsed_hours"] if len(legs) == 2 else "NA"
            samples = [first["source_id"]] + [leg["target_id"] for leg in legs]
            admission.append(dict(
                source=family, record_id=f"{family}/{contract}/{edge_id}", record_kind="natural_path",
                contract=contract, status="FROZEN_EXISTING", role=role, background=family,
                donor_or_cell_line=edge["source_canonical_donor_id"], culture_or_plate=edge["group_id"],
                component=component, sample_ids=";".join(samples), hours=f"{start:g}+{elapsed:g}"
                + (f"+{second:g}" if len(legs) == 2 else ""),
                condition=edge["condition_id"], evidence=FROZEN,
            ))
            schedules[(contract, family, role, edge["condition_id"], start, elapsed, second)].append(edge)
    for (contract, family, role, condition, start, elapsed, second), members in sorted(schedules.items()):
        coverage.append(dict(
            contract=contract, source=family, role=role, background=family, condition=condition,
            start_hours=start, sample_window_hours=elapsed, second_elapsed_hours=second,
            observations=len(members), trajectories_or_reference_groups=len({r["trajectory_id"] for r in members}),
            component_or_cell_line_count=len({r["component"] for r in members}), evidence=FROZEN,
        ))
    proxy = json.loads((HERE / PROXY).read_text(encoding="utf-8"))
    tested_windows = defaultdict(set)
    with (HERE / "../v2/evidence/reader_edges.csv").open(encoding="utf-8", newline="") as stream:
        reader_rows = list(csv.DictReader(stream))
    for row in reader_rows:
        tested_windows[row["role"]].add(int(row["edge"]))
    full_proxy_fit = {tuple(record["paths"]) for record in proxy["fits"] if record["fraction"] == 1.0}
    assert len(full_proxy_fit) == 1
    tested_windows["fit"].update(next(iter(full_proxy_fit)))
    assert all(window <= set(role_windows[role]) for role, window in tested_windows.items())
    graph = {
        "component_roles": component_role,
        "population_links": {
            key: {
                "component": row["component"], "donor": f"HipSci:{row['donor']}",
                "culture": f"{row['study']}/{row['culture']}", "pool": row["pool"],
                "physical_samples": [f"{row['study']}/{sid}" for sid in row["physical_samples"]],
                "cell_hash": row["cell_hash"],
            }
            for key, row in populations.items()
        },
    }
    split = {
        "source": FROZEN, "sha256": FROZEN_HASH,
        "edge_indices_by_frozen_role": dict(role_edges),
        "two_edge_window_indices_by_frozen_role": dict(role_windows),
        "strict_window_indices_by_role": {role: sorted(ids) for role, ids in tested_windows.items()},
        "current_auxiliary_training_edges": role_edges["fit"],
        "current_auxiliary_training_trajectories": proxy["auxiliary_unique_trajectories"],
        "current_auxiliary_edges_on_full_budget_windows": proxy["auxiliary_edges_overlapping_full_window_legs"],
        "current_budget_membership_source": PROXY,
    }
    assert {role: len(ids) for role, ids in role_edges.items()} == {
        "fit": 252, "development": 104, "historical_dev": 104,
    }
    assert {role: len(ids) for role, ids in tested_windows.items()} == {
        "fit": 82, "development": 33, "historical_dev": 43,
    }
    return graph, split


def category_values(obs, name):
    column = obs[name]
    categories = column["categories"].asstr()[:].tolist()
    return [None if code < 0 else categories[code] for code in column["codes"][:]]


def numeric_values(obs, name):
    return [float(value) if math.isfinite(value) else None for value in obs[name][:]]


def sciplex_metadata(admission, coverage):
    with h5py.File(HERE / SCI_SOURCE, "r") as archive:
        obs = archive["obs"]
        categories = obs["perturbation/categories"].asstr()[:].tolist()
        codes = {code: f"obs_condition_{code:03d}" for code in range(len(categories))}
        codes[categories.index("control")] = "reference"
        codes[-1] = None
        conditions = [codes[code] for code in obs["perturbation/codes"][:]]
        wells = Counter(zip(
            category_values(obs, "cell_line"), category_values(obs, "replicate"),
            category_values(obs, "plate"), numeric_values(obs, "time"), conditions,
            numeric_values(obs, "dose_value"), category_values(obs, "well"),
        ))
    source = "GSE139944"
    role = "historical_unassigned"
    reference_wells = defaultdict(list)
    summaries = defaultdict(list)
    graph_groups = {}
    for (line, repeat, plate, hours, condition, dose, well), cells in wells.items():
        if condition == "reference" and dose == 0:
            reference_wells[(line, repeat, plate, hours)].append(f"{source}/{plate}/{well}")
    for (line, repeat, plate, hours, condition, dose, well), cells in sorted(
        wells.items(), key=lambda entry: str(entry[0]),
    ):
        key = (line, repeat, plate, hours)
        if line is None:
            assert all(field is None for field in (repeat, plate, hours, condition, dose, well))
            admission.append(dict(source=source, record_id=f"{source}/unassigned", record_kind="unassigned_cells",
                                  contract="NA", status="INTEGRAL_IDENTITY_ABSENT", role="excluded",
                                  cells=cells, evidence=SCI_SOURCE))
            continue
        assert key in reference_wells and None not in (condition, dose, well)
        group = f"{source}/{line}/{repeat}/{plate}/{hours:g}h"
        component = f"{source}/cell_line/{line}"
        sample = f"{source}/{plate}/{well}"
        graph_groups[group] = {"cell_line": component, "plate": plate, "repeat_label": repeat,
                               "reference_wells": sorted(reference_wells[key]), "mother_culture": None}
        reference = condition == "reference"
        kind = "reference_well" if reference else "treatment_well"
        admission.append(dict(
            source=source, record_id=sample, record_kind=kind, contract="D0" if reference else "D1",
            status="METADATA_MATCHED", role=role, background=line, donor_or_cell_line=line,
            culture_or_plate=plate, component=component, reference_group=group, sample_ids=sample,
            hours=f"{hours:g}", condition=condition, dose_nM=dose, replicate=repeat, cells=cells,
            evidence=SCI_SOURCE,
        ))
        if not reference:
            summaries[(line, condition, dose, hours)].append((repeat, group))
    for (line, condition, dose, hours), records in sorted(summaries.items()):
        repeats = Counter(row[0] for row in records)
        coverage.append(dict(
            contract="D1", source=source, role=role, background=line, condition=condition,
            dose_nM=dose, sample_window_hours=hours, observations=len(records),
            trajectories_or_reference_groups=len({row[1] for row in records}),
            component_or_cell_line_count=1, replicate_labels=len(repeats),
            strict_exchange_eligible=sum(count > 1 for count in repeats.values()), evidence=SCI_SOURCE,
        ))
    assert len(wells) == 4993 and len(reference_wells) == 52 and len(summaries) == 2444
    assert sum(len(treatment) for treatment in summaries.values()) == 4888
    assert all(len(controls) == 2 for controls in reference_wells.values())
    return {"reference_group_links": graph_groups, "well_to_reference_membership": "data_admission.tsv",
            "cross_study_line_aliases": "unverified", "strict_component_role": role}


def historical_candidates(admission):
    contracts = {
        "GSE222368": "D0;D2/D3 candidate", "GSE333707": "D0",
        "GSE301263": "D0;D1/D2 candidate", "GSE327767": "D0 endpoints",
        "GSE289836": "D0;D3 design", "GSE334867": "D2/D3 historical",
        "GSE140802": "D2 historical", "GSE216521": "D2 historical",
        "GSE253739": "D3 design", "GSE306207": "D3 design", "GSE325674": "D4 historical design",
        "GSE310838": "D4 historical design",
    }
    for row in read_tsv(HERE / PREVIOUS):
        if row["record_kind"] == "frozen_adjacent_window":
            continue
        study = row["study_id"]
        admission.append(dict(
            source=study, record_id=f"{study}/{row['record_id']}", record_kind=row["record_kind"],
            contract=contracts[study], status=row["admission_status"], role=row["role"],
            donor_or_cell_line=row["canonical_donor_id"], culture_or_plate=row["culture_id"],
            component=row["physical_component_id"], sample_ids=";".join(row[f"sample_id_t{i}"] for i in range(3)),
            reference_group=row["control_id"], replicate=row["replicate_kind"], evidence=PREVIOUS,
        ))
    for source, contract in contracts.items():
        admission.append(study_summary(source, contract, "SEE_SOURCE_RECORDS", PREVIOUS))


def main():
    admission = []
    coverage = []
    natural_graph, natural_split = natural_metadata(admission, coverage)
    sciplex_graph = sciplex_metadata(admission, coverage)
    historical_candidates(admission)
    admission.extend([
        study_summary("Cuomo", "D2/D3", "FROZEN_EXISTING", FROZEN, "frozen_roles"),
        study_summary("Jerber", "D2/D3", "FROZEN_EXISTING", FROZEN, "frozen_roles"),
        study_summary("GSE139944", "D1", "METADATA_MATCHED", SCI_SOURCE, "historical_unassigned"),
        study_summary("Tabula_Sapiens_2", "D0", "EXPOSED_STATIC", "../../2026-12-04-pretrain-corpora/candidate-static-assets.json"),
        study_summary("MIX-Seq", "D1", "HISTORICAL_64_GENE_MEANS",
                      "../../2026-12-01-server-rollout/evidence/mixseq-receipt.json", "historical_unassigned"),
        study_summary("Human_Cytokine_Dictionary", "D1 candidate", "NESTED_LOCAL_SUBSETS",
                      "../../../docs/REMOTE_DATASETS_2026-12-07.md"),
        study_summary("LINCS_GSE92742", "D1 candidate", "REFERENCE_LINK_UNVERIFIED", "../../../DATASETS.md"),
        study_summary("WAVE", "D1 candidate", "LOCAL_ASSET_UNVERIFIED", "DATA_AUDIT.md"),
        study_summary("scPerturBench_PBMC", "D1 candidate", "HISTORICAL_ONLY", "../../2026-12-03-midstate150/benchmark/PROTOCOL.md"),
    ])
    ids = [row["record_id"] for row in admission]
    assert len(set(ids)) == len(ids)
    write_tsv("data_admission.tsv", ADMISSION_COLUMNS, admission)
    write_tsv("condition_support.tsv", SUPPORT_COLUMNS, coverage)
    write_json("identity_graph.json", {
        "schema": 1, "natural": natural_graph, "sci_plex": sciplex_graph,
        "candidate_identity_evidence": PREVIOUS,
        "unresolved": ["cross_asset_donor_and_line_aliases", "candidate_mother_culture_links",
                       "sci_plex_independent_culture_links", "unassigned_sci_plex_cell_identity"],
    })
    write_json("split_manifest.json", {
        "schema": 1, "scope": "historical exploration and metadata admission", "natural": natural_split,
        "sci_plex": {"role": "historical_unassigned", "training_or_test_split_frozen": False,
                     "independence_for_new_culture": "unverified", "strict_residual_exchange_blocks": 0},
        "independent_confirmation": {"natural_components": [], "sequential_action_panels": [],
                                     "matched_function_panels": []},
        "condition_codes": "sci-Plex3 positions in the existing H5AD obs/perturbation/categories array",
    })
    print(f"{len(admission)} admission rows, {len(coverage)} condition support rows")


if __name__ == "__main__":
    main()
