"""Freeze physical identities and verify the formal temporal archive."""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np


def digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(4 * 1024**2), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    work = path.with_suffix(path.suffix + ".tmp")
    work.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    work.replace(path)


def audit(corpus, out):
    source = corpus / "large/temporal"
    files = {name: digest(source / name) for name in ("edges.npz", "cell_manifest.tsv.gz")}
    receipt = json.loads((source / "receipt.json").read_text())
    assert all(sha == receipt["files"][name]["sha256"] for name, sha in files.items())
    with gzip.open(source / "cell_manifest.tsv.gz", "rt") as f:
        cells = list(csv.DictReader(f, delimiter="\t"))
    populations = defaultdict(list)
    for cell in cells:
        populations[cell["population_id"]].append(cell)

    metadata = []
    parent = {}

    def find(key):
        parent.setdefault(key, key)
        if parent[key] != key:
            parent[key] = find(parent[key])
        return parent[key]

    def connect(key, identities):
        for identity in identities:
            parent[find(identity)] = find(key)

    with np.load(source / "edges.npz", allow_pickle=False) as z:
        keys = ["source_id", "target_id", "trajectory_id", "group_id", "background_id", "split",
                "source_time_hours", "elapsed_hours", "condition_id", "source_canonical_donor_id", "event"]
        edge = {key: z[key].tolist() for key in keys}
        total = len(edge["split"])
        genes = z["feature_names"].tolist()
        norm = {key: z[key].item() for key in ("species", "expression_unit", "normalization_target_sum",
                                               "observation_unit", "source_kind", "protocol")}
        assert len(genes) == len(set(genes)) == 2048
        assert norm["normalization_target_sum"] == 10000 and norm["expression_unit"] == "log1p_normalized"
        for side in ("source", "target"):
            valid = z[f"{side}_valid"]
            observed = z[f"{side}_observed"]
            assert valid.shape == (total, 64) and observed.shape == (total, 2048)
            assert valid.dtype == observed.dtype == bool and valid.any(1).all() and observed.any(1).all()
            for i, pid in enumerate(edge[f"{side}_id"]):
                assert valid[i].sum() == len(populations[pid]), pid
        for pid, members in sorted(populations.items()):
            first = members[0]
            study, culture = first["study"], first["culture"]
            role = first["split"]
            plate_ids = sorted({row["library_or_plate"] for row in members})
            ids = [row["cell_id"] for row in sorted(members, key=lambda row: int(row["position"]))]
            assert len(ids) == len(set(ids))
            assert all(row["split"] == role and row["canonical_donor"] == first["canonical_donor"] for row in members)
            key = ("population", pid)
            connect(key, [("donor", first["canonical_donor"]), ("culture", study, culture),
                          *(("physical_sample", study, plate) for plate in plate_ids),
                          *(("cell", study, cell) for cell in ids)])
            metadata.append(dict(population=pid, study=study, culture=culture, pool=culture if study == "Jerber" else None,
                                 line=first["line"], donor=first["canonical_donor"], day=int(first["day"]),
                                 source_split=role, physical_samples=plate_ids, cells=len(ids),
                                 cell_hash=hashlib.sha256("\n".join(ids).encode()).hexdigest()))
        row_of = {row["population"]: row for row in metadata}
        for i, (start, end) in enumerate(zip(edge["source_id"], edge["target_id"])):
            a, b = row_of[start], row_of[end]
            assert a["source_split"] == b["source_split"] == edge["split"][i]
            assert a["donor"] == b["donor"] and edge["source_canonical_donor_id"][i] == "HipSci:" + a["donor"]
            assert a["study"] == b["study"] == edge["background_id"][i] and a["culture"] == b["culture"]
            assert a["day"] * 24 == edge["source_time_hours"][i]
            assert (b["day"] - a["day"]) * 24 == edge["elapsed_hours"][i] > 0
            assert edge["event"][i] == 0
            connect(("population", start), [("population", end), ("trajectory", edge["trajectory_id"][i])])
    connected = defaultdict(list)
    for population in metadata:
        connected[find(("population", population["population"]))].append(population)
    exclusions = []
    aliases = dict(train="fit", val="development", test="historical_dev")
    for members in sorted(connected.values(), key=lambda records: records[0]["population"]):
        component = hashlib.sha256("\n".join(p["population"] for p in members).encode()).hexdigest()[:16]
        roles = {p["source_split"] for p in members}
        if len(roles) > 1:
            exclusions.append(dict(component=component, roles=sorted(roles), reason="cross-role physical identity"))
        for population in members:
            population["component"] = component
            population["role"] = aliases[population["source_split"]] if len(roles) == 1 else "excluded"
    rows = []
    for i in range(total):
        record = {key: values[i] for key, values in edge.items()}
        pop = row_of[record["source_id"]]
        rows.append(dict(edge_index=i, role=pop["role"], component=pop["component"], **record))
    counts = dict(Counter(row["role"] for row in rows))
    assert counts["fit"] and counts["development"]
    static = corpus / "large/static"
    panel = digest(static / "genes.tsv")
    assert panel == json.loads((static / "index.json").read_text())["genes_sha256"]
    save(out / "split_manifest.json", dict(schema=1, frozen=True, source=str(source), checksums=files,
         genes_sha256=panel, feature_order_sha256=hashlib.sha256("\n".join(genes).encode()).hexdigest(),
         normalization=norm, independent_confirmation=[], historical_exposure="Original formal test is historical development",
         groups=dict(Counter(members[0]["role"] for members in connected.values())), populations=metadata, edges=rows,
         exclusions=exclusions))
    save(out / "data_audit.json", dict(edges=counts, cells=len(cells), populations=len(metadata),
         trajectories=len(set(edge["trajectory_id"])), components=len(connected),
         component_counts=dict(Counter(members[0]["role"] for members in connected.values())),
         cross_role_exclusions=exclusions, source_checksums=files, static_index_sha256=digest(static/"index.json"),
         panel_sha256=panel, measured_genes=receipt["observed_genes"], normalization=norm))
    print(json.dumps(counts))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
