"""Match author-corrected dose panels using only the predose frames."""

from hashlib import sha1
import json
from pathlib import Path
import sys
from urllib.parse import quote
from urllib.request import urlopen

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import linear_sum_assignment

from serial_flow import load
from shape import H


RAW = ("https://raw.githubusercontent.com/brocklab/Drug-Response-Dynamics-Model-Calibration/"
       "d854c6524c0a65d705924bc2f9ff69e1c3fee1b8/")


def cached(entry, dest):
    f = dest/Path(entry["path"]).name
    if not f.is_file():
        request = RAW+quote(entry["path"])
        with urlopen(request, timeout=25) as res:
            raw = res.read()
        assert len(raw) == entry["size"]
        assert sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() == entry["sha"]
        part = f.with_suffix(".part")
        part.write_bytes(raw)
        part.replace(f)
    raw = f.read_bytes()
    assert len(raw) == entry["size"]
    assert sha1(f"blob {len(raw)}\0".encode()+raw).hexdigest() == entry["sha"]
    return f


def match_arms(dataset_path, tree_path, work):
    cultures = load(dataset_path)
    tree = json.loads(tree_path.read_text(encoding="utf-8"))["tree"]
    curves, receipt = {}, []
    for plate in ("GH1915", "GH2003"):
        for doses in (3, 4, 5):
            e, = [r for r in tree if "-Cell-Count-Data/" in r["path"] and f"{plate}_{doses}treat_" in r["path"]]
            path = cached(e, work)
            rows = sorted([r for r in cultures if r.plate == plate and len(r.pulse) == doses], key=lambda r: r.well)
            tm = rows[0].time
            assert len(rows) == 12
            for row in rows:
                np.testing.assert_array_equal(row.time, tm)
            raw = np.expm1(np.column_stack([r.count for r in rows]))
            book = load_workbook(path, read_only=True, data_only=True)
            corrected = np.asarray(list(book.active.values), dtype=float)
            book.close()
            ct, cc = corrected[:, 0]+tm[0], corrected[:, 1:]
            assert cc.shape[1] == 12
            nearest = abs(tm[:, None]-ct[None, :]).argmin(axis=1)
            common = abs(tm-ct[nearest]) < 1e-6
            pre = (tm < 0.) & common
            assert pre.sum() >= 3
            assert (raw[pre] > 0.).all() and (cc[nearest[pre]] > 0.).all()
            a, b = (np.diff(np.log(v), axis=0) for v in (raw[pre], cc[nearest[pre]]))
            distance = abs(a[:, :, None]-b[:, None, :]).mean(0)
            i, assignment = linear_sum_assignment(distance)
            assert (i == np.arange(12)).all()
            second = np.sort(distance, axis=1)[:, 1]
            match = distance[i, assignment]
            assert max(match) < .02
            corr = cc[nearest][:, assignment]
            corr[~common] = np.nan
            curves[plate, doses] = {"time": tm, "raw": raw, "corrected": corr}
            receipt.append(dict(plate=plate, doses=doses, path=e["path"], git_blob=e["sha"], size=e["size"],
                                matches=len(i), pre_frames=int(pre.sum()), max_prematch_distance=float(max(match)),
                                min_separation=float(min(second-match)), corrected_times_matched=int(common.sum()),
                                mapping={r.well: int(assignment[j]+1) for j, r in enumerate(rows)}))
    return curves, receipt


def branch_at(arms, reference, times):
    vals = []
    for a in arms:
        t = a["time"]
        assert np.isin(np.r_[reference, times], t).all()
        indexes = np.searchsorted(t, np.r_[reference, times])
        raw = a["raw"][indexes]
        corrected = a["corrected"][indexes]
        endpoints = []
        for i in range(1, len(indexes)):
            valid = np.isfinite(corrected[[0, i]]).all(0) & (corrected[[0, i]] > 0).all(0) & (raw[[0, i]] > 0).all(0)
            assert valid.any()
            endpoints.append([int(valid.sum()), *[float(np.log(v[i, valid]/v[0, valid]).mean())
                                                   for v in (raw, corrected)]])
        vals.append(np.asarray(endpoints))
    return dict(arm_counts=[v[:, 0].astype(int).tolist() for v in vals],
                raw_log_branch=(vals[1][:, 1]-vals[0][:, 1]).tolist(),
                corrected_log_branch=(vals[1][:, 2]-vals[0][:, 2]).tolist())


def replicate(root, score, tree, out):
    data = json.loads(score.read_text(encoding="utf-8"))
    initialized = root/"panels/howard_trajectories.npz"
    (out/"authors").mkdir(exist_ok=True, parents=True)
    curves, receipt = match_arms(initialized, tree, out/"authors")
    records = []
    for m in data["menus"]:
        plate, depth = m["plate"], m["history_pulses"]
        decision = m["cut_h"]
        arms = [curves[plate, k] for k in (depth, depth+1)]
        t = arms[0]["time"]
        np.testing.assert_array_equal(t, arms[1]["time"])
        withdraw = m["endpoint_age"][0]-m["post_withdrawal_h"][0]
        phase_frames = [t[t < withdraw][-1], t[t >= withdraw][0]]
        before = m["cut_image_h"]
        main = branch_at(arms, before, m["endpoint_age"])
        bracketing = branch_at(arms, before, phase_frames)
        a, b = np.searchsorted(H, (48., 96.))
        p = m["scores"]["paired_linear"]["branch"]
        rebound = {"predicted": p[b]-p[a],
                   **{v: main[v][b]-main[v][a] for v in ("raw_log_branch", "corrected_log_branch")}}
        records.append(dict(plate=plate, history=depth, exposure_end_h=withdraw,
                            used_image_h=np.array(m["endpoint_age"]).tolist(), horizon_h=H.tolist(),
                            main=main, washout_bracket=bracketing, washout_image_h=phase_frames,
                            rebound_48_to_96=rebound))
    normalized, negative = {}, {}
    # Only measured ranges shared by both menu traces are used to interpolate.
    canonical_horizons = [12., 36., 48., 60., 72., 96.]
    for plate in sorted({r["plate"] for r in records}):
        two = [r for r in records if r["plate"] == plate]
        derived = []
        for r, meta in zip(two, (m for m in data["menus"] if m["plate"] == plate)):
            t = np.asarray(r["used_image_h"])-meta["cut_h"]
            lo = t.searchsorted(canonical_horizons)-1
            # The saved nearby frames may not bracket the first nominal horizon.
            # Evaluate the common overlap explicitly.
            keep = (lo >= 0) & (lo < len(t)-1)
            cand = np.array(canonical_horizons)[keep]
            derived.append((cand, [np.interp(cand, t, r["main"][v])
                                   for v in ("raw_log_branch", "corrected_log_branch")]))
        joint = np.intersect1d(*(z[0] for z in derived))
        a, b = [np.array(cur)[:, np.isin(val, joint)] for val, cur in derived]
        normalized[plate] = dict(horizon_h=joint.tolist(), raw_log_double_difference=(b-a)[0].tolist(),
                                 corrected_log_double_difference=(b-a)[1].tolist())
        earlier, later = [m for m in data["menus"] if m["plate"] == plate]
        eligible = [h for h in earlier["endpoint_age"] if h < later["cut_h"]]
        before = earlier["cut_image_h"]
        times = curves[plate, 4]["time"]
        pre = times[times <= before-24.][-1]
        arms = [curves[plate, n] for n in (4, 5)]
        negative[plate] = dict(h=(np.array(eligible)-earlier["cut_h"]).tolist(),
                               past_24h=branch_at(arms, pre, [before]), future=branch_at(arms, before, eligible))
    comparison = {}
    for name in ("raw_log_branch", "corrected_log_branch"):
        targets = np.array([m["main"][name] for m in records])
        for key in data["menus"][0]["scores"]:
            pred = np.array([m["scores"][key]["branch"] for m in data["menus"]])
            delta = pred-targets
            anchor = np.searchsorted(H, 48.)
            mask = H != 48.
            comparison.setdefault(name, {})[key] = dict(
                anchor_abs_branch_error=float(abs(delta[:, anchor]).mean()),
                nonanchor_abs_branch_error=float(abs(delta[:, mask]).mean()),
                nonanchor_anchored_shape_error=float(abs(delta[:, mask]-delta[:, [anchor]]).mean()),
                signs_at_anchor=int(np.count_nonzero(pred[:, anchor]*targets[:, anchor] > 0.)))
    (out/"corrected.json").write_text(json.dumps(dict(sources=receipt, menus=records, common_clock=normalized,
                                                      identical_4th_dose_check=negative, score_sensitivity=comparison),
                                                 indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    replicate(*(Path(a) for a in sys.argv[1:]))
