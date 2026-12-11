"""Independent first-round exposure audit. Does not import exposure.score."""
import hashlib
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def main():
    archive = ROOT / "exposure/wells.npz"
    with np.load(archive, allow_pickle=False) as loaded:
        labels = loaded["labels"]
        means = loaded["mean"]
        counts = loaded["count"]
        genes = loaded["genes"]
        source_hash = str(loaded["archive_sha256"])
    records = {}
    inventory = []
    for time, repeat, plate in sorted(set(map(tuple, labels[:, :3]))):
        indices = [i for i, row in enumerate(labels) if tuple(row[:3]) == (time, repeat, plate)]
        controls = [i for i in indices if labels[i, 4].lower() == "control"]
        reference = sum(means[i] * int(counts[i]) for i in controls) / sum(int(counts[i]) for i in controls)
        treated = [i for i in indices if i not in controls]
        inventory.append(dict(time=time, repeat=repeat, plate=plate, controls=len(controls),
                              control_cells=int(counts[controls].sum()), treated=len(treated),
                              treated_cells=int(counts[treated].sum()),
                              cell_min=int(counts[treated].min()) if treated else None,
                              cell_median=float(np.median(counts[treated])) if treated else None,
                              cell_max=int(counts[treated].max()) if treated else None,
                              under20=int(sum(counts[treated] < 20))))
        for i in treated:
            key = (time, repeat, labels[i, 4], float(labels[i, 5]))
            assert key not in records
            records[key] = (means[i] - reference, plate, int(counts[i]))
    conditions = sorted({key[2:] for key in records})
    conditions = [key for key in conditions if all((time, repeat, *key) in records
                  for time in ("24.0", "72.0") for repeat in ("rep1", "rep2"))]
    rows = []
    for source, target in (("rep2", "rep1"), ("rep1", "rep2")):
        early = {key: records["24.0", source, *key][0] for key in conditions}
        early_cost = {key: float(np.linalg.norm(early[key]) / np.sqrt(len(genes))) for key in conditions}
        pooled = np.mean(list(early.values()), axis=0)
        for plate in sorted({records["72.0", target, *key][1] for key in conditions}):
            keys = [key for key in conditions if records["72.0", target, *key][1] == plate]
            actual_vectors = np.stack([records["72.0", target, *key][0] for key in keys])
            actual = np.linalg.norm(actual_vectors, axis=1) / np.sqrt(len(genes))
            grouped = {dose: [key for key in conditions if key[1] == dose] for _, dose in conditions}
            vectors = {
                "zero": np.zeros_like(actual_vectors),
                "pooled_24": np.stack([pooled for _ in keys]),
                "condition_vector_24": np.stack([early[key] for key in keys]),
                "dose_vector_24": np.stack([np.mean([early[k] for k in grouped[key[1]]], axis=0) for key in keys]),
            }
            forecasts = {name: np.linalg.norm(value, axis=1) / np.sqrt(len(genes))
                         for name, value in vectors.items()}
            forecasts["dose_cost_24"] = np.array([np.mean([early_cost[k] for k in grouped[key[1]]]) for key in keys])
            for arm, prediction in forecasts.items():
                all_scores, matched_scores = [], []
                for left, right in itertools.combinations(range(len(keys)), 2):
                    predicted_difference = prediction[left] - prediction[right]
                    actual_difference = actual[left] - actual[right]
                    score = 0.5 if abs(predicted_difference) <= 1e-10 or abs(actual_difference) <= 1e-10 else float(
                        np.sign(predicted_difference) == np.sign(actual_difference))
                    all_scores.append(score)
                    if keys[left][1] == keys[right][1]:
                        matched_scores.append(score)
                tied = np.flatnonzero(prediction <= prediction.min() + 1e-10)
                row = dict(plate=plate, target_repeat=target, source_repeat=source, arm=arm, n=len(keys),
                           pairs=len(all_scores), matched_pairs=len(matched_scores), winners=len(tied),
                           regret=float(np.mean(actual[tied]) - actual.min()),
                           concordance=float(np.mean(all_scores)), within_dose=float(np.mean(matched_scores)),
                           scalar_mae=float(np.mean(abs(prediction - actual))))
                if arm in vectors:
                    row["vector_rmse"] = float(np.mean(np.linalg.norm(vectors[arm] - actual_vectors, axis=1)
                                                       / np.sqrt(len(genes))))
                rows.append(row)
    original = json.loads((ROOT / "exposure/first.json").read_text())
    original_rows = {(row["arm"], row["plate"]): row for row in original["folds"]}
    differences = []
    for row in rows:
        saved = original_rows[row["arm"], row["plate"]]
        for metric in ("regret", "concordance", "within_dose", "scalar_mae", "vector_rmse"):
            if metric in row:
                differences.append(abs(row[metric] - saved[metric]))
    macro = {}
    for arm in forecasts:
        selected = [row for row in rows if row["arm"] == arm]
        macro[arm] = {metric: float(np.mean([row[metric] for row in selected]))
                      for metric in ("regret", "concordance", "within_dose", "scalar_mae", "vector_rmse")
                      if metric in selected[0]}
        for metric, value in macro[arm].items():
            differences.append(abs(value - original["macro"][arm][metric]))
    panel_path = ROOT.parent / "v4/r3_deep/round4/wells.npz"
    with np.load(panel_path, allow_pickle=False) as panel:
        panel_equal = bool(np.array_equal(panel["genes"], genes))
        panel_source_equal = str(panel["archive_sha256"]) == source_hash
    result = dict(conditions=len(conditions), drugs=len({key[0] for key in conditions}), genes=len(genes),
                  source_archive_sha256=source_hash, wells_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  max_first_difference=max(differences), panel_equal=panel_equal,
                  panel_source_equal=panel_source_equal, inventory=inventory, folds=rows, macro=macro)
    (ROOT / "review/exposure-check.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(json.dumps({key: result[key] for key in ("conditions", "drugs", "max_first_difference", "macro", "inventory")},
                     indent=2))


if __name__ == "__main__":
    main()
