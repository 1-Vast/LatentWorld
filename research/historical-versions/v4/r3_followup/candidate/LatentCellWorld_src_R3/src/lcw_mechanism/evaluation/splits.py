from __future__ import annotations
from collections import defaultdict
import hashlib
import json


def connected_components(records, *, relation_fields):
    """Compute indivisible units BEFORE split/HVG/normalization/model fitting.

    Include sample/control IDs in the SAME physical namespace by passing a tuple
    ("sample_id", "control_id") inside relation_fields. donor/pool inclusion is
    an explicit protocol choice; connected components may make a split impossible.
    """
    n = len(records)
    parent = list(range(n))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        parent[root(a)] = root(b)
    for spec in relation_fields:
        fields = (spec,) if isinstance(spec, str) else tuple(spec)
        seen = {}
        for i, record in enumerate(records):
            for field in fields:
                value = record.get(field)
                if value is None or value == "":
                    continue
                key = str(value)
                if key in seen:
                    union(i, seen[key])
                else:
                    seen[key] = i
    components = defaultdict(list)
    for i in range(n):
        components[root(i)].append(i)
    return sorted(components.values(), key=lambda c: c[0])


def audit_split(records, *, relation_fields, split_key="split"):
    if not records or not relation_fields:
        raise ValueError("Records and explicitly declared relation fields are required")
    if any(r.get(split_key) not in {"train", "validation", "test"} for r in records):
        raise ValueError("Every record needs train/validation/test membership")
    groups = connected_components(records, relation_fields=relation_fields)
    conflicts = []
    for indices in groups:
        splits = sorted({records[i][split_key] for i in indices})
        if len(splits) > 1:
            conflicts.append({"rows": indices, "splits": splits})
    return {"status": "passed" if not conflicts else "failed",
            "n_components": len(groups), "component_sizes": [len(g) for g in groups],
            "conflicts": conflicts, "relations": list(relation_fields),
            "manifest_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()}


def require_clean_split(records, *, relation_fields):
    report = audit_split(records, relation_fields=relation_fields)
    if report["conflicts"]:
        raise ValueError("Shared physical/biological component crosses train/validation/test")
    return report
