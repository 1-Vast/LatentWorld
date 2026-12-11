"""Independently reconstruct Teague Figure 4 statistics and audit frozen predictions on the server."""
import argparse
import gzip
import hashlib
import json
import shutil
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.io import loadmat

from prepare import BLOBS, COMMIT, FILES


def stats(values):
    valid = np.asarray(values, dtype=np.float64).ravel()
    valid = valid[np.isfinite(valid)]
    if not valid.size:
        return [0, np.nan, np.nan, np.nan, np.nan]
    return [len(valid), valid.sum() / len(valid), *np.percentile(valid, [25, 50, 75])]


def expected_schedules(date):
    doses = [0, 1, 5, 10, 25, 50, 250, 1000]
    if date == "220812":
        return [(d, t) for d in (0, 10) for t in (0, 20, 22.5, 25, 27.5, 30, 32.5, 35, 42)]
    return [(d, t) for t in ((42,) if date == "220609" else (42, 32)) for d in doses]


def read_table(panel, name):
    return pd.read_csv(panel / name, sep="\t", dtype={"date": str})


def check_panel(raw, panel):
    receipt = json.loads((panel / "manifest.json").read_text())
    assert receipt["commit"] == COMMIT
    cut = float(receipt["cut_hours"])
    conditions = read_table(panel, "conditions.tsv")
    signal = read_table(panel, "signal.tsv.gz")
    prefix = read_table(panel, "prefix.tsv.gz")
    endpoints = read_table(panel, "endpoint.tsv.gz")
    cells = read_table(panel, "endpoint_cells.tsv.gz")
    cols = ["date", "condition"]
    keys = ["signal_field", "frame"]
    expected_prefix = signal.merge(conditions[cols + ["use_in_branch"]], on=cols, validate="many_to_one")
    expected_prefix = expected_prefix.query("hours < @cut and use_in_branch == 1")[signal.columns]
    pd.testing.assert_frame_equal(prefix.sort_values(cols + keys).reset_index(drop=True),
                                  expected_prefix.sort_values(cols + keys).reset_index(drop=True))
    for frame in (signal, prefix, endpoints, cells):
        assert not ((frame.date == "220812") & (frame.condition == 18)).any()
    assert not prefix.empty and prefix.hours.max() < cut
    checks = {}
    for date, hashes in BLOBS.items():
        for name, wanted in zip(FILES, hashes):
            path = raw / date / name
            h = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
            with path.open("rb") as f:
                for data in iter(lambda: f.read(2**20), b""):
                    h.update(data)
            if h.hexdigest() != wanted:
                raise ValueError(f"source file hash mismatch: {date}/{name}")
        schedule = expected_schedules(date)
        arms = conditions.loc[conditions.date == date].sort_values("condition")
        np.testing.assert_array_equal(arms.condition, np.arange(1, len(schedule) + 1))
        np.testing.assert_equal(arms[["initial_ldn_nm", "bmp_duration_hours"]].values, schedule)
        expected_include = [(t >= cut and t > 0 and not (date == "220812" and i == 18))
                            for i, (_, t) in enumerate(schedule, 1)]
        np.testing.assert_equal(arms.use_in_branch.values, expected_include)
        live = loadmat(raw / date / "allSignalData.mat", variable_names=["tvec", "Sall"])
        time, fields = live["tvec"].reshape(-1), live["Sall"]
        fixed = loadmat(raw / date / "combinedExpressionData.mat", variable_names=["m"])["m"]
        signal_groups = signal.loc[signal.date == date].groupby(["condition", "signal_field"], sort=False)
        cell_groups = cells.loc[cells.date == date].groupby(["condition", "if_field"], sort=False)
        endpoint_groups = endpoints.loc[endpoints.date == date].set_index(["condition", "if_field"], verify_integrity=True)
        expected_signal_count = expected_cell_count = expected_endpoint_count = 0
        for c in range(len(schedule)):
            if date == "220812" and c == 17:
                continue
            for f in range(fields.shape[2]):
                observed = signal_groups.get_group((c+1, f+1)).sort_values("frame")
                np.testing.assert_equal(observed.frame.values, np.arange(1, len(time)+1))
                np.testing.assert_allclose(observed.hours.values, time, atol=1e-11, rtol=0)
                recovered = [stats(frame) for frame in fields[:, c, f]]
                np.testing.assert_allclose(observed[["n","mean","q25","median","q75"]], recovered,
                                           rtol=1e-11, atol=1e-11, equal_nan=True)
                expected_signal_count += len(time)
            for f, observed in enumerate(fixed[c]):
                if not observed.size:
                    continue
                row = endpoint_groups.loc[(c+1, f+1)]
                frame = cell_groups.get_group((c+1, f+1)).sort_values("local_cell")
                np.testing.assert_equal(frame.local_cell.values, np.arange(1, len(observed) + 1))
                np.testing.assert_allclose(frame[["isl1", "nanog"]], observed[:, [1, 3]], rtol=1e-12, atol=1e-12)
                assert row.n_cells == len(observed)
                for channel, marker in [(1, "isl1"), (3, "nanog")]:
                    actual = row[[marker + "_" + name for name in ("n", "mean", "q25", "median", "q75")]]
                    np.testing.assert_allclose(actual.to_numpy(float), stats(observed[:, channel]), rtol=1e-11, atol=1e-11)
                expected_endpoint_count += 1
                expected_cell_count += len(observed)
        assert expected_signal_count == len(signal.loc[signal.date == date])
        assert expected_cell_count == len(cells.loc[cells.date == date])
        assert expected_endpoint_count == len(endpoint_groups)
        checks[date] = {"conditions": len(schedule), "signal_field_frames": expected_signal_count,
                        "if_fields": expected_endpoint_count, "if_cells": expected_cell_count,
                        "frame_hours_range": [float(time[0]), float(time[-1])],
                        "frame_intervals_hours": sorted(set(np.diff(time).round(6)))}
    return {"commit": COMMIT, "cut_hours": cut, "prefix_frames": len(prefix), "dates": checks}


def poisoned_panel(panel, destination, date, cut):
    """Change only the held-out future while preserving IDs, schedules and missingness."""
    destination.mkdir()
    for path in panel.iterdir():
        if path.is_file():
            shutil.copyfile(path, destination / path.name)
    changes = {}
    for name in ("signal.tsv.gz", "endpoint.tsv.gz", "endpoint_cells.tsv.gz"):
        changes[name] = 0
        with gzip.open(panel/name, "rt") as src, gzip.open(destination/name, "wt") as dest:
            header = src.readline()
            dest.write(header)
            cols = header.rstrip().split("\t")
            for line in src:
                values = line.rstrip("\n").split("\t")
                row = dict(zip(cols, values))
                if row["date"] != date or ("hours" in row and float(row["hours"]) < cut):
                    dest.write(line)
                    continue
                cond = int(row["condition"])
                for j, key in enumerate(cols):
                    if name == "signal.tsv.gz" and key in ("mean","q25","median","q75"):
                        values[j] = str(float(values[j]) * 1.7 + 4 + cond + float(row["hours"])/7)
                    elif key.split("_")[0] in ("isl1", "nanog") and not key.endswith("_n"):
                        factor = 1.4 if key.startswith("isl1") else 0.6
                        values[j] = str(factor * (float(values[j]) + 151*cond + 9*int(row["if_field"])))
                dest.write("\t".join(values) + "\n")
                changes[name] += 1
        if not changes[name]:
            raise ValueError(f"no held-out future to blind: {date} {name}")
    return changes


def terminal_coordinate_derivatives(times, stops, rates, tau):
    """Closed-form impulse responses on the saved midpoint-integration clock."""
    dt = np.diff(times)
    k = np.where(times[None,:-1] < stops[:,None], rates[0], rates[1])
    kh = k*dt
    # Propagate a unit signal impulse by a product, then integrate the impulse
    # with the chronological or exponentially weighted trapezoid kernel.
    factors = 1-kh+kh**2/2
    impulse = np.column_stack((np.ones(len(stops)), np.cumprod(factors,axis=1)))
    average = (impulse[:,1:]+impulse[:,:-1])/2
    terminal_weight = tau*(-np.expm1(-dt/tau))*np.exp(-(times[-1]-times[1:])/tau)
    J = np.zeros((len(stops),3,3))
    J[:,0,0] = impulse[:,-1]
    J[:,1,0] = average@dt
    J[:,1,1] = 1.
    J[:,2,0] = average@terminal_weight
    J[:,2,2] = np.exp(-(times[-1]-times[0])/tau)
    return J


def check_predictions(panel, run, model, scratch):
    p = dict(np.load(run / "predictions.npz", allow_pickle=False))
    weights = dict(np.load(run / "weights.npz", allow_pickle=False))
    summary = json.loads((run / "summary.json").read_text())
    arms = read_table(panel, "conditions.tsv").query("use_in_branch == 1").copy()
    signal = read_table(panel, "signal.tsv.gz").query("n > 0")
    curves = signal.groupby(["date","condition","hours"], sort=True)["mean"].mean()
    ifcells = read_table(panel, "endpoint_cells.tsv.gz")
    for col in ("isl1", "nanog"):
        ifcells[col] = np.log1p(ifcells[col].clip(lower=0))
    markers = ifcells.groupby(["date","condition","if_field"])[["isl1","nanog"]].mean().groupby(level=[0,1]).mean()
    dates = sorted(np.unique(p["date"]))
    t = p["time"]
    cut = float(summary["cut_hours"])
    mid = np.flatnonzero(t == cut).item()
    endpoint = p["truth"]
    unique_pairs, common = [], {}
    baseline_mode = summary["baseline_rule"]
    def close(a,b):
        np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-10)
    for date in dates:
        subset = arms.loc[arms.date == date]
        base_rows = []
        for row in subset.itertuples():
            trace = curves.loc[date, row.condition]
            hours = trace.index.to_numpy()
            masks = {"t<0": hours < -1e-8, "t=0": abs(hours) <= 1e-8, "0<=t<=1": (hours>=-1e-8)&(hours<=1+1e-8)}
            base_rows.append((row.initial_ldn_nm, row.bmp_duration_hours, trace[masks[baseline_mode]].mean()))
        frame = pd.DataFrame(base_rows, columns=["dose","stop","value"])
        baseline = frame.groupby(["dose","stop"]).value.mean().groupby(level=0).mean().mean()
        ix = np.flatnonzero(p["date"] == date)
        close(p["baseline"][ix], baseline)
        assert len(ix) == len(subset)
        for i in ix:
            condition = p["condition"][i]
            row = subset[subset.condition == condition].iloc[0]
            assert p["dose"][i] == row.initial_ldn_nm and p["duration"][i] == row.bmp_duration_hours
            curve = curves.loc[date,condition]
            nearest = np.argmin(abs(curve.index.to_numpy() - 42.0))
            close(p["observed_terminal_hour"][i], curve.index[nearest])
            close(endpoint[i], [curve.iloc[nearest]/baseline, *markers.loc[(date,condition)].to_numpy()])
        for dose in sorted(np.unique(p["dose"][ix])):
            subset_ids = ix[p["dose"][ix]==dose]
            ordered = sorted(subset_ids, key=lambda i:p["duration"][i])
            unique_pairs.extend(combinations(ordered,2))
            # Reconstruct both lawful initializations using source frames and elapsed hours.
            for boundary, name in ((1., "initial_state"), (cut, "observed_mid_z")):
                grid = np.arange(0,boundary+.125,.25)
                observations = []
                for i in subset_ids:
                    trace = curves.loc[date,p["condition"][i]]
                    h = trace.index.to_numpy()
                    available = h <= 1+1e-8 if boundary == 1 else h < cut-1e-8
                    observations.append(np.interp(grid,h[available],trace.to_numpy()[available]/baseline))
                mean = np.mean(observations,axis=0)
                dt = np.diff(grid)
                level = (mean[:-1]+mean[1:])/2
                tau = summary["leak_half_life_hours"]/np.log(2)
                remaining = np.exp(-(grid[-1]-grid[1:])/tau)
                z = [mean[-1], np.sum(level*dt), np.sum(level*tau*(-np.expm1(-dt/tau))*remaining)]
                close(p[name][subset_ids],np.broadcast_to(z,(len(subset_ids),3)))
            for key in ("open_path", "observed_path", "swap_path", "prior_path"):
                a = p[key][subset_ids,:mid+1]
                np.testing.assert_array_equal(a, np.broadcast_to(a[0],a.shape))
            close(p["mid_z"][subset_ids], p["open_path"][subset_ids,mid])
            close(p["observed_mid_z"][subset_ids], p["observed_path"][subset_ids,mid])
    a,b = p["pair_early"],p["pair_late"]
    np.testing.assert_array_equal(np.column_stack((a,b)), np.array(unique_pairs))
    np.testing.assert_equal(p["date"][a],p["date"][b])
    np.testing.assert_equal(p["dose"][a],p["dose"][b])
    assert np.all(p["duration"][b] > p["duration"][a])
    close(p["pair_lead_from_origin_hours"],p["duration"][a]-t[0])
    close(p["pair_lead_from_cut_hours"],p["duration"][a]-cut)
    for left,right in zip(a,b):
        common_hours = t <= p["duration"][left]
        np.testing.assert_array_equal(p["open_path"][left,common_hours],p["open_path"][right,common_hours])
    close(p["truth_delta"], endpoint[b]-endpoint[a])
    close(p["zero_delta"],0.)
    methods = [k.removesuffix("_endpoints") for k in p if k.endswith("_endpoints")]
    required = {"current","integral","leaky","observed_current","observed_integral","observed_leaky",
                "swap_integral","swap_leaky","prior_integral","direct","observed_direct"}
    assert required == set(methods)
    for name in methods:
        close(p[name+"_delta"], p[name+"_endpoints"][b]-p[name+"_endpoints"][a])
    # Integrate the two memories independently from the recorded signal.
    # Restart at the cut because measured and exchanged memories can jump there.
    tau = summary["leak_half_life_hours"]/np.log(2)
    for key in ("open_path","observed_path","swap_path","prior_path"):
        z = p[key]
        delta = np.diff(t[mid:])
        level = .5*(z[:,mid:-1,0]+z[:,mid+1:,0])
        close(np.diff(z[:,mid:,1],axis=1),level * delta)
        retained = np.exp(-delta/tau)
        close(z[:,mid+1:,2], retained*z[:,mid:-1,2]+tau*(1-retained)*level)
    for key in ("current","integral","leaky"):
        close(p[key+"_endpoints"][:,0], p["open_path"][:,-1,0])
    close(p["swap_path"][:,mid,0],p["mid_z"][:,0])
    # Read every comparator on the saved natural readout scales.
    expected_models = required | {"common", "common_scaled", "zero"}
    jacobians = {key:np.empty((len(endpoint),3,3)) for key in ("current","integral","leaky")}
    derived = {}
    for fold, date in enumerate(dates):
        train = weights[f"f{fold}_train_rows"]
        test = weights[f"f{fold}_test_rows"]
        assert set(weights["date"][train]) == set(BLOBS)-{date}
        assert set(weights["date"][test]) == {date}
        np.testing.assert_array_equal(sorted(set(train)|set(test)),np.arange(len(weights["date"])))
        assert not set(train)&set(test)
        near = np.flatnonzero(p["date"]==date)
        J = terminal_coordinate_derivatives(t[mid:],p["duration"][near],weights[f"f{fold}_field"][:2],tau)
        diagnostics = {}
        for path, kind in enumerate(("current","integral","leaky")):
            knots,beta,bias=[weights[f"f{fold}_{kind}_{v}"] for v in ("knots","beta","bias")]
            zz = p["open_path"][near,-1,path]
            assert np.all(np.diff(knots)>=0) and np.min(J)>=0
            # Sorted slope segments; an endpoint exactly on a knot enters the
            # right segment for each nonnegative coordinate impulse.
            segment = np.searchsorted(knots,zz,side="right")
            reader_slope = np.cumsum(beta,axis=0)[segment]
            jac = np.concatenate((J[:,0:1],reader_slope[:,:,None]*J[:,None,path,:]),axis=1)
            jacobians[kind][near] = jac
            saved = p[kind+"_endpoint_cut_jacobian"][near]
            close(saved,jac)
            diagnostics[kind] = dict(endpoint_max_abs=float(np.max(np.abs(saved-jac))),
                                     endpoints_equal_to_knot=int(np.any(zz[:,None]==knots,axis=1).sum()))
            for tag,source in (("", "open"),("observed_","observed"),("swap_","swap"),("prior_","prior")):
                if tag+kind not in methods:
                    continue
                zz=p[source+"_path"][near,-1,path]
                xr=np.column_stack((zz,np.maximum(0,zz[:,None]-knots)))
                close(p[tag+kind+"_endpoints"][near,1:], xr@beta+bias)
        d=np.log1p(p["dose"][near])/np.log(1001.)
        h=p["duration"][near]/42.
        z=p["initial_state"][near]
        xd=np.column_stack((d,d*d,h,h*h,d*h,d*h*h,d*d*h,z,z*h[:,None],z*d[:,None]))
        close(p["direct_endpoints"][near],xd@weights[f"f{fold}_direct_beta"]+weights[f"f{fold}_direct_bias"])
        measured = p["observed_mid_z"][near]
        xm = np.column_stack((xd,measured,measured*h[:,None],measured*d[:,None]))
        observed_direct = xm@weights[f"f{fold}_observed_direct_beta"]+weights[f"f{fold}_observed_direct_bias"]
        close(p["observed_direct_endpoints"][near],observed_direct)
        derived[date] = dict(rows=int(len(near)), endpoint_jacobians=diagnostics,
                            observed_direct_max_abs=float(np.max(np.abs(p["observed_direct_endpoints"][near]-observed_direct))))
        # The other branching date is the only source of empirical paired contrasts.
        # 220609 contains only continuous exposures and offers no within-dose contrasts.
        other_pairs = np.flatnonzero(p["date"][a]!=date)
        for j in np.flatnonzero(p["date"][a]==date):
            dose = p["dose"][a[j]]
            distance = abs(np.log1p(p["dose"][a[other_pairs]])-np.log1p(dose))
            near_dose = other_pairs[np.isclose(distance,distance.min())]
            start, end = p["duration"][a[j]], p["duration"][b[j]]
            gap = abs(p["duration"][a[near_dose]]-start)+abs(p["duration"][b[near_dose]]-end)
            nearest = near_dose[np.isclose(gap,gap.min())]
            span = p["duration"][b[nearest]]-p["duration"][a[nearest]]
            close(p["common_delta"][j],p["truth_delta"][nearest].mean(axis=0))
            close(p["common_scaled_delta"][j], (p["truth_delta"][nearest]*((end-start)/span)[:,None]).mean(axis=0))
            same = p["dose"][a[nearest[0]]] == dose
            kind = "outside_training_pair_grid"
            if same and np.isclose(gap.min(),0):
                kind = "exact"
            elif same and start in (32.,32.5) and end==42.:
                matching = (p["duration"][a[near_dose]]>=32)&(p["duration"][a[near_dose]]<=32.5)&(p["duration"][b[near_dose]]==42)
                if matching.any():
                    kind = "nearest32_to_42"
            assert p["pair_kind"][j]==kind and p["pair_same_training_dose"][j]==same
        for group, scores in summary["dates"][date].items():
            ix = np.flatnonzero((p["date"][a]==date) & ((group=="all") | (p["pair_kind"]==group)))
            assert len(ix) and expected_models == scores.keys()
            for kind, result in scores.items():
                err = (p[kind+"_delta"][ix]-p["truth_delta"][ix])**2
                frame = pd.DataFrame(err).assign(dose=p["dose"][a[ix]])
                per = frame.groupby("dose").mean()
                close(np.sqrt(per.mean(axis=0)),result["dose_macro_rmse"])
                assert len(ix)==result["pairs"]
                for dose, row in per.iterrows():
                    close(row.to_numpy(),result["mse_by_dose"][str(dose)])
        common[date] = {"conditions":int(len(near)), "pairs":int((p["date"][a]==date).sum()),
                        "span_hours":sorted(set((p["duration"][b]-p["duration"][a])[p["date"][a]==date]))}
    for kind,J in jacobians.items():
        expected = J[b]-J[a]
        saved = p[kind+"_delta_cut_jacobian"]
        close(saved,expected)
        for date in dates:
            mask = p["date"][a]==date
            record = derived[date]["endpoint_jacobians"][kind]
            record["pairs"] = int(mask.sum())
            record["pair_max_abs"] = float(np.max(np.abs((saved-expected)[mask])))
    # Compare forecasts after replacing only future outcomes in each held date.
    flow_keys = ["open_path","observed_path","swap_path","prior_path","initial_state","observed_mid_z","mid_z","baseline"]
    parity = {}
    for fold, date in enumerate(dates):
        tmp_panel, tmp_out = scratch/("data"+date), scratch/("out"+date)
        changed = poisoned_panel(panel,tmp_panel,date,cut)
        subprocess.run([sys.executable,"-B",str(model),"--panel",str(tmp_panel),"--out",str(tmp_out)],check=True)
        blinded=dict(np.load(tmp_out/"predictions.npz", allow_pickle=False))
        bw=dict(np.load(tmp_out/"weights.npz", allow_pickle=False))
        np.testing.assert_array_equal(blinded["date"],p["date"])
        np.testing.assert_array_equal(blinded["condition"],p["condition"])
        select=p["date"]==date
        maxdiff=0.
        for k in flow_keys+[name+"_endpoints" for name in methods]+[name+"_endpoint_cut_jacobian" for name in jacobians]:
            maxdiff=max(maxdiff,float(np.max(abs(blinded[k][select]-p[k][select]))))
            close(blinded[k][select],p[k][select])
        for k in ["common_delta","common_scaled_delta","zero_delta"]+[name+"_delta_cut_jacobian" for name in jacobians]:
            close(blinded[k][select[a]],p[k][select[a]])
        for k in weights:
            if k.startswith(f"f{fold}_"):
                close(weights[k],bw[k])
        truth_change=np.abs(blinded["truth"][select]-endpoint[select]).max(axis=0)
        assert (truth_change>0).all()
        parity[date]={"changed_rows":changed,"max_abs_forecast_change":maxdiff,
                      "max_abs_truth_change":truth_change.tolist()}
    date_macro={}
    for method in methods+["zero","common","common_scaled"]:
        mses=[np.square(summary["dates"][d]["all"][method]["dose_macro_rmse"]) for d in dates]
        date_macro[method] = np.sqrt(np.mean(mses,axis=0)).tolist()
    return {"dates":common,"future_blinding":parity, "date_then_dose_equal_rmse":date_macro,
            "observed_direct_and_cut_jacobians":derived}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", type=Path, help="Directory containing model predictions, weights and summary. Replays both blinded folds.")
    parser.add_argument("--model", type=Path, default=Path(__file__).with_name("signal_flow.py"))
    args = parser.parse_args()
    result = {"panel": check_panel(args.raw, args.panel)}
    if args.run:
        with TemporaryDirectory(dir=args.out.parent) as tmp:
            result["model"] = check_predictions(args.panel, args.run, args.model, Path(tmp))
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result))
