"""Verify locked scores, the anchored analytic endpoint and a fresh fit in a second directory."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import run


def projected_endpoint(tr, x, level, cfg):
    r = tr.mean(0)
    e = r[1] - r[0]
    late = r[2] - r[1]
    acc = late - e
    derivative = e - acc / 2
    shape = np.array([e, late]).T
    dist = np.sum(np.square(shape[:, None] - shape), axis=2)
    positive = dist[dist > 0]
    band = np.median(positive) / 4 if positive.size else 1.
    agreement = np.abs(acc) / np.maximum(np.mean(np.abs(tr[:, 0] - 2 * tr[:, 1] + tr[:, 2]), axis=0), 1e-10)
    z = x - r[0]
    out = []
    for j in range(len(derivative)):
        if level == 1:
            w = np.ones(len(e))
        elif level == 2:
            w = ((e >= 0) == (e[j] >= 0)) & ((late >= 0) == (late[j] >= 0))
        elif level == 3:
            w = np.arange(len(e)) == j
        else:
            w = np.exp(-dist[j] / max(band, 1e-10))
        w = w / w.sum()
        delta = ((z * derivative) @ w) / max(w @ derivative**2 + 0.25*np.mean(derivative**2), 1e-10)
        if level >= 5:
            delta *= agreement[j]
        if level == 6:
            delta = np.clip(delta,-.5,.5)
        out.append(r[2,j] + cfg["carry"] * z[:,j] + cfg["scale"] * delta * 2 * acc[j])
    return np.stack(out, axis=1)


def verify(root, replay):
    rows = json.loads((root.parent / "scores.json").read_text())
    checked_scores = 0
    arrays = 0
    score_delta = 0.
    collapse_delta = 0.
    independent_units = defaultdict(list)
    for key, fold in run.folds():
        arr = np.load(root / key / "predictions.npz")
        second = np.load(replay / key / "predictions.npz")
        assert set(second.files) == set(arr.files)
        for k in arr.files:
            np.testing.assert_array_equal(arr[k], second[k])
            arrays += 1
        sc = json.loads((root / key / "config.json").read_text())
        for level in range(1, 7):
            plain = projected_endpoint(arr["train"], arr["x"], level, sc[str(level)])
            collapse_delta = max(collapse_delta,float(np.max(np.abs(plain - arr[str(level)]))))
        actual = run.outcomes(fold)
        for item in [r for r in rows if r["key"]==key]:
            use = arr["groups"] == item["group"]
            for k, value in item["scores"].items():
                raw = np.linalg.norm(arr[k][use] - actual[use],axis=1) / np.sqrt(actual.shape[1])
                score_delta = max(score_delta,float(np.abs(raw.mean() - value)))
                checked_scores += 1
            pool = key if key == "external_muscle" else key.rsplit("_",1)[0]
            independent_units[pool].append(item)
    assert collapse_delta < 1.e-11 and score_delta < 1.e-12
    verify = dict(archives=len(list(run.folds())), arrays_equal=arrays, independently_scored=checked_scores,
                  maximum_score_difference=score_delta, maximum_direct_collapse_difference_rounds_1_6=collapse_delta,
                  score_files_equal=(root.parent/"scores.json").read_bytes()==(replay.parent/"scores.json").read_bytes())
    assert verify["score_files_equal"]
    summary = {}
    for k, subset in independent_units.items():
        scores = {method:float(np.mean([r["scores"][method] for r in subset])) for method in subset[0]["scores"]}
        wins = {method:int(sum(r["scores"]["selected"] < r["scores"][method]-1e-12 for r in subset)) for method in scores}
        accepted = [sum(r["trace"][i]["accepted"] for r in subset) for i in range(8)]
        configs = [r["selected"] for r in subset]
        shuffle = [scores[f"shuffle_{j:02d}"] for j in range(16)]
        summary[k] = dict(groups=[r["group"] for r in subset], scores=scores, selected_wins=wins,
                          rounds_accepted=accepted, configurations=configs,
                          independently_retuned_shuffles_at_least_as_good=int(np.sum(np.array(shuffle)<=scores["selected"]+1e-12)))
    run.write(root.parent / "verification.json",verify)
    run.write(root.parent / "summary.json",summary)
    print(json.dumps(verify))
    for k, d in summary.items():
        print(k,[(s,round(d["scores"][s],5)) for s in ("selected","carry","lupts","shared_stage","direct_sweep","archive_ridge","archive_open")])


if __name__=="__main__":
    verify(Path("locked"), Path("replay/locked"))
