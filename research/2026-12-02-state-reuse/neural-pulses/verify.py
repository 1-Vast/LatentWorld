"""Independently reconstruct per-window truth, per-field RMSE and selected predictions."""
import hashlib
import json
import numpy as np
from bridge import HERE, PULSES, PREVIOUS, PATTERN, SEEDS, dump, estimate, fit, rows, sha


def group_scores(info, predicted, actual, ref):
    count = 0
    field_scores = []
    for r, pairs in ref["by_repeat_pair"].items():
        sub = np.flatnonzero(info[:,0] == int(r))
        horizons = []
        for pair, expected in pairs.items():
            keep = sub[(info[sub,2] == int(pair[0])) & (info[sub,3] == int(pair[1]))]
            delta = predicted[keep, :2] - actual[keep]
            rmse = np.linalg.norm(delta, axis=0) / np.sqrt(len(keep))
            np.testing.assert_allclose(rmse, expected, rtol=0, atol=1e-12)
            horizons.append(rmse)
            count += len(rmse)
        field_scores.append(np.mean(horizons))
    np.testing.assert_allclose(np.mean(field_scores), ref["macro"], rtol=0, atol=1e-12)
    return count


def recorded(panel_file, pattern, info, seq):
    x, mid, end = (np.zeros((len(info), w)) for w in (3, 3, 2))
    tracks = {}
    with np.load(panel_file, allow_pickle=False) as panel:
        bits = np.array(list(pattern), dtype=int)
        for rep in (4,5):
            y, light, track = [panel[f"r{rep}_{k}"] for k in ("y","light","track")]
            slots = np.flatnonzero(light)
            starts = [t for t in range(11,len(light)-199) if np.array_equal(
                slots[(slots >= t)&(slots <= t+180)] - t, np.flatnonzero(bits)*10)]
            assert len(starts) == 1
            hit = np.flatnonzero(info[:,0] == rep)
            ids, grid = info[hit,4].astype(int), info[hit,1].astype(int)
            base = starts[0]+10*grid
            np.testing.assert_array_equal(info[hit,2:4], np.stack([bits[grid],bits[grid+1]],1))
            for out, offsets in [(x,(-1,-5,-11)), (mid,(9,5,-1)), (end,(19,15))]:
                out[hit] = y[ids[:,None],base[:,None]+np.array(offsets)]
            tracks[f"{seq}_{rep}"] = len(np.unique(track[ids]))
    return x, mid, end, tracks


def main():
    rec = json.loads((HERE/"scores.json").read_text())
    strict = json.loads((HERE/"strict.json").read_text())
    assert sha(HERE/"predictions.npz") == rec["archive_sha256"]
    assert sha(HERE/"development.json") == rec["development_sha256"]
    assert sha(HERE/"strict-predictions.npz") == strict["array_sha256"]
    assert sha(HERE/"STRICT.md") == strict["protocol_sha256"]
    # Git can check out the training source files with different line endings.
    # The portable fingerprints were derived from the verified original bytes.
    source_lf = json.loads((HERE/"dependency-source-lf.json").read_text())
    for p, checksum in rec["dependencies"].items():
        path = PREVIOUS.parents[1]/p
        if sha(path) != checksum:
            assert p in source_lf and p.endswith(".py"), p
            canonical = path.read_bytes().replace(b"\r\n", b"\n")
            assert hashlib.sha256(canonical).hexdigest() == source_lf[p], p
    tr = rows((1,2,3))
    replay_model = fit("paired", 7, tr[:,5:8], tr[:,2:4], tr[:,11:13], tr[:,8:11], rec["selected_updates"])
    errors, count, tracks = [], 0, {}
    comparisons = {}
    with np.load(HERE/"predictions.npz") as archive, np.load(HERE/"strict-predictions.npz") as reduced:
        for seq, pattern, file in [("original", PATTERN,"panel.npz"),("complement",
                "".join("0" if c=="1" else "1" for c in PATTERN), "complement-panel.npz")]:
            key = lambda k: seq+"_"+k
            info = archive[key("info")]
            x, m, y, unique = recorded(PULSES/file, pattern, info, seq)
            tracks.update(unique)
            for k, value in [("initial", x), ("actual_midpoint", m), ("actual", y)]:
                np.testing.assert_array_equal(value, archive[key(k)])
            p = estimate(*replay_model, x, info[:,2:4], "paired")
            for k in p:
                errors.append(np.max(np.abs(p[k]-archive[key(f"paired_7_{k}")])).item())
            for arm, score in rec["results"][seq].items():
                count += group_scores(info, archive[key(arm)], m[:,:2] if arm.endswith("midpoint") else y, score)
            for mode in ("paired","end_only","direct"):
                for k in ("open",) if mode=="direct" else ("open","midpoint","reset","erased",
                                                             "wrong_real","wrong_predicted","swap_changes"):
                    ensemble = sum(archive[key(f"{mode}_{s}_{k}")] for s in SEEDS) / len(SEEDS)
                    np.testing.assert_array_equal(ensemble, archive[key(f"{mode}_{k}")])
            for mode in ("paired","end_only"):
                for k, score in strict["results"][mode][seq].items():
                    pred = reduced[f"{mode}_{seq}_{k}"]
                    count += group_scores(info, pred, m[:,:2] if k=="midpoint" else y, score)
            comparisons[seq] = {k: np.mean([x for v in rec["results"][seq][k]["by_repeat_pair"].values()
                 for x in v.values()],axis=0).tolist() for k in ("paired_open","end_only_open","direct_open",
                                                                   "prior_open","paired_reset")}
        si = reduced["training_info"]
        coords = lambda offsets: {(r,sid,t*10+j) for r,t,a,b,sid in si for j in offsets}
        assert not coords((5,9)).intersection(coords((-11,-5,-1,15,19)))
        assert len(coords((5,9))) == strict["unique_middle_values"]
    assert max(errors) == 0.
    dump(HERE/"verification.json", dict(independent_group_horizon_metrics=count,
         unique_tracks_per_schedule_repeat=tracks, by_endpoint_order_9_5=comparisons,
         replay_paired_seed7_both_schedules_max_abs=max(errors), strict_midpoint_overlap=0))
    print(count, max(errors), comparisons)


if __name__ == "__main__":
    main()
