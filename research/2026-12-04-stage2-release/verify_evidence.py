"""Rebuild the compact release evidence from existing server summaries."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def subset(mapping, keys):
    return {k: mapping[k] for k in keys}


def collect(archive_root):
    supplemented = Path("lcw_different100_8mTduj")
    nested = Path("lcw_chla_readout100_20261204")
    historical = Path("lcw_oracle50_20261204/head")
    hashes = {}

    def raw(directory, filename):
        path = directory / filename
        data = (archive_root / path).read_bytes()
        hashes[path.as_posix()] = hashlib.sha256(data).hexdigest()
        return data

    def load(directory, filename):
        return json.loads(raw(directory, filename))

    results = load(supplemented, "scores.json")
    methods = ["supplemented", "shared_cov", "kernel", "model", "model_predicted", "model_skip", "model_swap", "model_swap_predicted"]
    assisted = {
        menu: {m: subset(results[menu][m], ("mean", "cvar20", "severe_regret", "max", "n")) for m in methods}
        for menu in ("primary_low_r3", "primary_all_r3")
    }
    decisions = load(supplemented, "decisions.json")
    assisted["replicate_stable_pairs_by_stage"] = {k: len(v) for k, v in decisions["pairs"].items()}
    assisted["stable_pair_results"] = subset(decisions["counts"], methods)
    assisted["rna_and_function_relative_mse_improvement"] = load(supplemented, "retention.json")["summary"]
    assisted["observed_vs_direct_lineage_bootstrap"] = load(supplemented, "paired.json")["model vs kernel"]["ci"]
    sweep = load(supplemented, "robust-scores.json")["low0"]
    assisted["rotated_well_and_source_mean_regret"] = {m: sweep[m][0] for m in ("supplemented", "kernel_measured", "model_measured", "model_skip")}
    assisted["archived_identical_json_count"] = raw(supplemented, "replay-final.log").count(b"byte-identical ")
    q = load(nested, "CHLA9_results.json")
    methods = ["common", "direct_full", "measured_direct", "own", "swapped"]
    unassisted = dict(
        lineages=q["origins"], held_fold_rows=q["rows"],
        mean_regret=subset(q["scores"], methods), stable_pair_results=subset(q["flip"], methods),
        pair_count=q["pairs"],
        by_stage=dict(Counter(row["stage"] for row in load(nested, "diagnostic.json")["geometry"])),
        identical_arrays=load(nested, "replay.json")["numerical_arrays"],
    )
    pdo = load(nested, "PDO_results.json")
    unassisted["organoids"] = {"mean_regret": subset(pdo["scores"], methods), "pair_count": pdo["pairs"],
                               "strict": pdo["flip"]["own"]["strict"]}
    unassisted["cross_plate_melanoma"] = {
        r["source_to_target"]: {"pair_count": r["stable_pair_coordinates"], "strict": subset(r["strict"], methods)}
        for r in load(nested, "cross_plate.json")
    }
    baseline = load(historical, "confirmation.json")["CHLA9_low"]
    historical_scores = {m: baseline["metrics"][m]["regret"] for m in ("own", "swap", "shared", "same_observed", "old_direct_full")}
    for directory in (supplemented, nested, historical):
        for filename in ("PROTOCOL.md", "REPORT.md"):
            raw(directory, filename)
    for filename in ("metrics.py", "readout.py", "verification.json"):
        raw(supplemented, filename)
    return {"supplemented_100": assisted, "unassisted_100": unassisted, "unassisted_50_mean_regret": historical_scores,
            "archive_sha256": hashes}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path)
    parser.add_argument("--write", type=Path, help="write a fresh extract instead of verifying the published one")
    args = parser.parse_args()
    result = collect(args.archive_root)
    if args.write:
        args.write.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    elif result != json.loads(Path(__file__).with_name("evidence.json").read_bytes()):
        raise SystemExit("Evidence values or archive fingerprints differ")
    else:
        print(f"Verified all release values and {len(result['archive_sha256'])} archive fingerprints.")
