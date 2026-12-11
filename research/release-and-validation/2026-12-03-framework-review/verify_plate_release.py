"""Replay the release first-leg scorer on the Howard whole-plate holdout."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np


def verify(project, study):
    sys.path.insert(0, str(project))
    from src.world.first_leg_evaluation import first_leg_change_scores

    with (study / "rows.csv").open(newline="", encoding="utf8") as source:
        rows = list(csv.DictReader(source))
    with np.load(study / "predictions.npz", allow_pickle=False) as archive:
        delta = archive["mid"][:, 0]
    assert len(rows) == len(delta)
    held, counts = [], Counter()
    for r, forecast_change in zip(rows, delta):
        if r["split"] != "external":
            continue
        plate, hour, arm = r["plate"], float(r["hour"]), r["a"]
        well = plate + "/" + r["well"]
        origin = np.array([float(r["o"])])
        held.append(dict(group=plate, start_id=well, target_id=well+"/mid",
                         backgrounds=(r["line"],), schedule=("first exposure",), durations=(hour,), context=(),
                         panel=np.array([True]), start_rna=origin, truth=origin+float(r["m"]),
                         prediction=origin+forecast_change, plate=plate, evaluation_arm=arm))
        counts[plate, hour, arm] += 1

    expected = {(plate, hour, arm): 12 for plate, hour in (
        ("GH1915", 72.), ("GH1950", 24.), ("GH2003", 70.25)) for arm in ("0", "1")}
    assert counts == expected and len({r["start_id"] for r in held}) == len(held) == 72
    # The plate diagnostic consumes only held observations and frozen forecasts.
    score = first_leg_change_scores([], held)["within_plate"]
    assert (score["groups"], score["origins"], score["strata"]) == (3, 72, 6)
    reference = -0.017096594827563427
    assert abs(score["r2"] - reference) < 1e-12, score
    return dict(whole_plates=3, physical_wells=72, centered_r2=score["r2"],
                archived_r2=reference, max_abs_difference=abs(score["r2"]-reference),
                strata=[dict(plate=p, hours=h, arm=a, wells=n) for (p,h,a),n in sorted(counts.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project", "study", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.project.resolve(), args.study.resolve())
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(report))
