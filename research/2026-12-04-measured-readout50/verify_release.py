"""Check the archived decision gate and hashes of its evidence before publication."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8-sig"))


def main():
    rounds = read("head/rounds.json")
    count = {lane: len({row["prediction_sha256"] for row in log}) for lane, log in rounds.items()}
    assert count == {"readout": 50, "origin": 50, "same_observed": 50}
    table = read("head/confirmation.json")["CHLA9_low"]
    metrics = table["metrics"]
    comparisons = {k: metrics["own"]["regret"]-metrics[k]["regret"]
                   for k in ("shared", "origin", "same_observed", "swap", "old_direct_full")}
    assert any(gap >= 0 for gap in comparisons.values())
    fixed = next(row for row in read("head/fixed_pair.json") if row["clones"] == ["C12", "D4"])
    control = read("head/author_controls.json")
    for rows, key in [(fixed, "predicted"), (control, "pred")]:
        assert all(v > 0 for v in rows["follow"][0]) and all(v < 0 for v in rows["follow"][1])
        assert rows["first"][0] > 0 > rows["first"][1]
        assert all(v < 0 for v in rows[key]["own"])
    support = read("head/training_support.json")
    positives = [len(d["by_prefix"]["Vemurafenib"]["both_front"]) for d in support.values()]
    assert sorted(positives) == [0, 1]
    rep = read("rep/verification.json")
    assert rep["initial_reversals"] == 209 and rep["both_follow"] == 35
    check = read("head/verification.json")
    assert check["scoring_checks"] == 662 and check["maximum_difference"] < 1e-12
    assert read("validation/replay.json")["max_abs_error"] < 1e-12
    files = ["PROTOCOL.md", "REPORT.md", "head/REPORT.md", "head/lock.json", "head/rounds.json",
             "head/confirmation.json", "head/verification.json", "head/replicate_verification.json",
             "head/training_support.json", "head/author_controls.json", "head/fixed_pair.json",
             "rep/REPORT.md", "rep/verification.json", "validation/validation.json",
             "validation/REPORT.md", "validation/replay.json", "scout/REPORT.md"]
    print(json.dumps({"unique_development_predictions": count, "primary_observed_minus_baseline": comparisons,
                      "same_first_training_reliably_positive_counts_in_examples": sorted(positives),
                      "predicted_midpoint_condition": "not met",
                      "sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in files}},
                     indent=2))


if __name__ == "__main__":
    main()
