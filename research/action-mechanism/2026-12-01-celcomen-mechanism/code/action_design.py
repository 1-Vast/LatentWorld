"""Check support of per-condition, state-dependent contrasts using recorded source inputs."""
import hashlib
import json
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parents[1]
RESEARCH = HERE.parent
WELLS = RESEARCH / "v4/r3_deep/round4/wells.npz"
MANIFEST = RESEARCH / "phase4_r2/results/reactome_panel/program_manifest.json"
PROGRAMS = ("R-HSA-6802952", "R-HSA-4420097", "R-HSA-9770562", "R-HSA-5628897",
            "R-HSA-6798695", "R-HSA-8856828")


def main():
    with np.load(WELLS, allow_pickle=False) as data:
        genes, base, labels = data["genes"], data["reference"], data["well_labels"]
    entries = {p["id"]: p for p in json.loads(MANIFEST.read_text(encoding="utf8"))["programs"]}
    membership = np.column_stack([np.isin(genes, entries[k]["members"]) for k in PROGRAMS])
    counts = membership.sum(axis=0)
    assert min(counts) > 0
    state = base @ (membership / counts)
    condition = np.char.add(np.char.add(labels[:, 4], "|"), labels[:, 5])
    line, repeat = labels[:, 0], labels[:, 1]
    results = []
    for held in np.unique(line):
        for repeats in ("rep1", "both"):
            train = (line != held)
            if repeats == "rep1":
                train &= repeat == "rep1"
            # Reference vectors are exactly shared by all candidates on a plate.
            _, plate_rows = np.unique(labels[train, :3], axis=0, return_index=True)
            source = state[train][plate_rows]
            scale = source.std(axis=0)
            assert min(scale) > 0
            rows = np.column_stack([np.ones(len(state)), (state - source.mean(axis=0)) / scale])
            rank_list, residuals = [], []
            for name in np.unique(condition):
                chosen = condition == name
                _, singular, vh = np.linalg.svd(rows[train & chosen], full_matrices=False)
                keep = singular > singular[0] * 1e-10
                orth = vh[keep]
                query = rows[(line == held) & chosen]
                remainder = query - (query @ orth.T) @ orth
                residuals.extend(np.linalg.norm(remainder, axis=1) / np.linalg.norm(query, axis=1))
                rank_list.append(int(keep.sum()))
            results.append(dict(held_line=held, training_repeats=repeats, conditions=len(rank_list),
                                min_rank=min(rank_list), max_rank=max(rank_list), columns=rows.shape[1],
                                supported=int(np.count_nonzero(np.asarray(residuals) <= 1e-8)),
                                queries=len(residuals), relative_residual_min_median_max=[
                                    float(v) for v in np.quantile(residuals, [0., .5, 1.])]))
    receipt = {"sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (WELLS, MANIFEST, Path(__file__), HERE / "evidence/action-design-protocol.md")},
               "programs": [{"id": key, "name": entries[key]["name"], "measured_members": int(count),
                             "atlas_members": len(entries[key]["members"])} for key, count in zip(PROGRAMS, counts)],
               "folds": results}
    (HERE / "evidence/action-design.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
