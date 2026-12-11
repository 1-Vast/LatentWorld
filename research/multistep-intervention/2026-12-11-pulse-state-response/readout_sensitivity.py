"""Compare two measured BEAS-2B reporter ratios on the archived pulse/sham pairs."""
import argparse
import json
import re
from pathlib import Path

import numpy as np


DATES = ("2024-10-22", "2024-11-27", "2024-12-23", "2025-02-04")
READOUTS = ("raw", "background_corrected")
MINUTES = np.arange(1, 10)


def describe(curves):
    if not curves:
        return None
    average = np.mean(curves, axis=0)
    return {key: {"curve": row.tolist(), "plus2": float(row[1]), "plus6": float(row[5])}
            for key, row in zip(READOUTS, average)}


def average_children(children):
    values = [item["readouts"] for item in children]
    if any(row is None for row in values):
        return None
    return describe([[row[k]["curve"] for k in READOUTS] for row in values])


def well_summary(panel_path, archive_path):
    with np.load(panel_path, allow_pickle=False) as field:
        times, tracks, light = (field[k] for k in ("time", "track", "light"))
        signals = np.stack((field["y"], field["y_background_corrected"]))
    if (not np.all(np.diff(times) == 1) or not np.all(np.diff(tracks) > 0)
            or signals.shape != (2, len(tracks), len(times)) or light.shape != times.shape):
        raise ValueError(f"Unexpected reporter axes in {panel_path}")
    first = int(np.flatnonzero(light)[0])
    # Transfer admits a fixed baseline if at least five of the eleven frames are available.
    fixed_ok = np.isfinite(signals[:, :, max(0, first - 11):first]).sum(axis=2) >= 5
    pairs, curves, surviving = [], [], set()
    with np.load(archive_path, allow_pickle=False) as bank:
        pair_ids = sorted(int(m[1]) for key in bank.files
                          if (m := re.fullmatch(r"fixed_(\d+)_track", key)))
        for pair in pair_ids:
            key = f"fixed_{pair}"
            ids = bank[key + "_track"]
            rows = np.searchsorted(tracks, ids)
            if (np.any(rows >= len(tracks)) or not np.array_equal(tracks[rows], ids)
                    or len(np.unique(ids)) != len(ids)):
                raise ValueError(f"Unmatched or repeated track in {archive_path}:{key}")
            event, sham, gap = map(int, bank[key + "_event"])
            t, s = event - int(times[0]), sham - int(times[0])
            if (min(t, s) < 11 or max(t, s) + 9 >= len(times) or abs(t - s) < 21
                    or light[t] != 1 or light[t+1:t+10].any() or light[s:s+10].any()):
                raise ValueError(f"Incompatible pulse/sham clock in {archive_path}:{key}")
            on, off = (signals[:, rows, i-1:i+10] for i in (t, s))
            contrast = (on[:, :, 1:] - on[:, :, :1]) - (off[:, :, 1:] - off[:, :, :1])
            np.testing.assert_allclose(contrast[0], bank[key + "_truth"], rtol=1e-6, atol=1e-7)
            complete = np.isfinite(on).all(axis=2) & np.isfinite(off).all(axis=2)
            for i in (t, s):
                complete &= np.isfinite(signals[:, rows[:, None], i - np.array([1, 5, 11])]).all(axis=2)
            complete &= fixed_ok[:, rows]
            if not complete[0].all():
                raise ValueError(f"Archived raw track fails its own eligibility in {archive_path}:{key}")
            common = complete.all(axis=0)
            if common.any():
                curves.append(contrast[:, common, 1:].mean(axis=1))
                surviving.update(ids[common].tolist())
            pairs.append({"pair_id": pair, "pulse_minute": event, "sham_minute": sham, "gap": gap,
                          "archived_tracks": len(rows), "common_tracks": int(common.sum())})
    return {"archived_pairs": len(pairs), "used_pairs": len(curves),
            "archived_cell_pairs": sum(p["archived_tracks"] for p in pairs),
            "common_cell_pairs": sum(p["common_tracks"] for p in pairs),
            "distinct_common_tracks": len(surviving), "readouts": describe(curves), "pairs": pairs}


def summarize(root):
    dates = {}
    for date in DATES:
        wells = {}
        for repetition, panel in ((1, root / "beas"), (2, root / "beas" / "rep2")):
            archive = root / f"transfer_beas{repetition}" / f"{date}_branches.npz"
            wells[str(repetition)] = well_summary(panel / f"{date}.npz", archive)
        dates[date] = {"wells": wells, "readouts": average_children(wells.values())}
    count_keys = ("archived_pairs", "used_pairs", "archived_cell_pairs", "common_cell_pairs")
    for info in dates.values():
        info["counts"] = {k: sum(w[k] for w in info["wells"].values()) for k in count_keys}
    return {"minutes_after_pulse": MINUTES.tolist(), "dates": dates,
            "counts": {k: sum(d["counts"][k] for d in dates.values()) for k in count_keys},
            "readouts": average_children(dates.values()),
            "contrast": "(pulse[h]-pulse[-1])-(sham[h]-sham[-1]); both reporter log ratios are nuclear/whole-image",
            "support": "Archived fixed track IDs, both readouts finite in both arms at -11,-5,-1,0..9; each readout has at least five valid pre-first-pulse fixed-baseline frames.",
            "weighting": "Common tracks within each pair, nonempty pairs within well, both wells within date, four dates. An empty required well makes its date and the overall curve unavailable.",
            "scope": "Measured reporter contrasts at different times in the same tracks. Overlapping windows and paired wells share experimental conditions."}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path, help="Run containing beas/ and transfer_beas{1,2}/")
    cli.add_argument("--out", required=True, type=Path, help="Output JSON")
    args = cli.parse_args()
    result = summarize(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
