"""Predeclared transfer and yield sensitivity comparisons for 24 to 72 hours."""
import json

import numpy as np

from score import HERE, prepare, rms, summarize


def run():
    observed = prepare(HERE / "wells.npz")
    reps = ("rep1", "rep2")
    keys = sorted({key[2:] for key in observed
                   if all((t, r, *key[2:]) in observed for t in ("24.0", "72.0") for r in reps)})
    drugs = np.array([drug for drug, _ in keys])
    doses = np.array([dose for _, dose in keys])
    rows = []
    for source, target in [reps, reps[::-1]]:
        early = np.stack([observed["24.0", source, *k][0] for k in keys])
        early_ref = np.stack([observed["24.0", target, *k][0] for k in keys])
        late = np.stack([observed["72.0", target, *k][0] for k in keys])
        plates = np.array([observed["72.0", target, *k][1] for k in keys])
        counts = np.array([observed["24.0", source, *k][2] for k in keys])
        late_counts = np.array([observed["72.0", target, *k][2] for k in keys])
        alpha = np.empty(len(keys))
        for drug in sorted(set(drugs)):
            train = drugs != drug
            alpha[~train] = np.clip(np.sum(early[train]*early_ref[train])/np.sum(early[train]**2), 0, 1)
        vectors = {"zero": early*0, "full": early, "half": early*.5,
                   "cross_early": early*alpha[:, None]}
        for plate in sorted(set(plates)):
            pick = plates == plate
            keep = pick & (counts >= np.median(counts[pick])) & (late_counts >= np.median(late_counts[pick]))
            higher_yield = summarize(late[keep], rms(early[keep]), plates[keep], doses[keep])[0]
            rows.append(dict(plate=plate, source=source, target=target,
                             n_all=int(pick.sum()), cells_24_median=float(np.median(counts[pick])),
                             cells_72_median=float(np.median(late_counts[pick])),
                             early_slope_range=[float(min(alpha[pick])), float(max(alpha[pick]))],
                             vector={name: float(rms(v[pick]-late[pick]).mean()) for name,v in vectors.items()},
                             count_within_dose={name: summarize(late[pick], val[pick], plates[pick], doses[pick])[0]["within_dose"]
                                                for name,val in {"count": counts, "inverse": 1./counts}.items()},
                             high_yield={"n": higher_yield["n"], "pairs": higher_yield["matched_pairs"],
                                         "within_dose": higher_yield["within_dose"], "dose_control": .5}))
    return {"plates": rows, "macro_vector": {key: float(np.mean([r["vector"][key] for r in rows]))
                                             for key in rows[0]["vector"]},
            "macro_high_yield": float(np.mean([r["high_yield"]["within_dose"] for r in rows])),
            "macro_count": {key: float(np.mean([r["count_within_dose"][key] for r in rows]))
                            for key in rows[0]["count_within_dose"]}}


if __name__ == "__main__":
    result = run()
    (HERE / "second.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(json.dumps(result, indent=2))
