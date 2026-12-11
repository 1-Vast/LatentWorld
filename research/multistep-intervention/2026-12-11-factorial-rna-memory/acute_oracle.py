"""Post-hoc readout and 1 h restart diagnostics for the seven GSE120862 single-donor holdouts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.linalg import expm


def double_difference(x):
    return (x[1, 1] - x[1, 0]) - (x[0, 1] - x[0, 0])


def average_square(x):
    return float(np.mean(np.square(x)))


def metrics(q, projection, pred):
    floor = average_square(q - projection)
    inside = average_square(pred - projection)
    total = average_square(pred - q)
    np.testing.assert_allclose(total, floor + inside, rtol=2e-9, atol=1e-12)
    return dict(total=total, outside_floor=floor, inside_error=inside)


def main(panel, out):
    with np.load(panel, allow_pickle=False) as p:
        unit, history, action, stage = (p[k] for k in ("unit", "history", "action", "stage"))
        unit = unit.astype(str)
        y, gene = p["expression"], p["gene"].astype(str)
    with (out / "scores.csv").open(newline="") as f:
        main_scores = {(r["unit"], r["method"], r["metric"]): float(r["mse"])
                       for r in csv.DictReader(f) if r["n_held"] == "1"}
    donors = {}
    per_method = {}
    for path in sorted(out.glob("held1_fold*.npz")):
        with np.load(path, allow_pickle=False) as f:
            person = str(f["test_unit"].item())
            test = f["test"][0]
            np.testing.assert_array_equal(np.sort(test.ravel()), np.flatnonzero(unit == person))
            if person in donors or person in f["train_unit"]:
                raise ValueError(f"Duplicate/overlapping holdout {person}")
            np.testing.assert_array_equal(history[test], np.broadcast_to(np.arange(2)[:,None,None],test.shape))
            np.testing.assert_array_equal(action[test], np.broadcast_to(np.arange(2)[None,:,None],test.shape))
            np.testing.assert_array_equal(stage[test], np.broadcast_to(np.arange(3),test.shape))
            gg, score = f["genes"], f["score"]
            np.testing.assert_array_equal(gene[gg], f["gene"].astype(str))
            np.testing.assert_array_equal(score,np.setdiff1d(np.arange(len(gg)),f["marker"]))
            raw = np.asarray(y[test[:,:,1:]][...,gg], dtype=float)
            np.testing.assert_allclose(raw, f["truth"][0])
            common = np.isfinite(raw[...,score]).all(axis=(0,1,2))
            np.testing.assert_array_equal(common, f["observed_score"][0])
            cols = score[common]
            if not len(cols):
                raise ValueError(f"No measurable genes for {person}")
            basis = f["basis"]
            readout = basis[cols]
            u, singular, _ = np.linalg.svd(readout, full_matrices=False)
            rank = int(np.sum(singular > max(readout.shape) * np.finfo(float).eps * singular[0]))
            u = u[:, :rank]
            true1, true4 = double_difference(raw[...,cols])
            q = {"interaction_at4":true4, "interaction_cut_to4":true4-true1}
            projections = {k: u @ (u.T @ value) for k,value in q.items()}
            actual_cut = raw[:,:,0]
            if not np.isfinite(actual_cut).all():
                raise ValueError("Full-cut restart requires the complete calibration gene axis for each 1 h biopsy")
            true_z1 = (actual_cut - f["center"]) @ basis
            details = dict(scored_genes=len(cols), decoder_rank=rank, eligible_genes=len(gg), metrics={})
            for name,target in q.items():
                details["metrics"][name] = dict(zero_prediction=average_square(target),
                                                outside_floor=average_square(target - projections[name]),
                                                signal_in_readout=average_square(projections[name]), methods={})
            def record(method, predicted1, predicted4, compare_csv):
                for name, predicted in (("interaction_at4",predicted4),
                                        ("interaction_cut_to4",predicted4-predicted1)):
                    m = metrics(q[name], projections[name], predicted)
                    if compare_csv:
                        np.testing.assert_allclose(main_scores[person,method,name],m["total"],rtol=3e-6,atol=1e-9)
                    details["metrics"][name]["methods"][method] = m
                    per_method.setdefault((name,method),[]).append(m)
            for w in (1,4):
                for kind in ("open","obs15"):
                    method = f"flow{w}_{kind}"
                    contrast = double_difference(f["z_"+method][0]) @ readout.T
                    stored = double_difference(f["pred_"+method][0].astype(float)[...,cols])
                    np.testing.assert_allclose(contrast,stored,rtol=1e-5,atol=4e-6)
                    record(method,contrast[0],contrast[1],True)
                advance = expm(3. * f[f"recover{w}"])
                z4 = true_z1 @ advance[:3,:3].T + advance[:3,3]
                pred1 = double_difference(true_z1) @ readout.T
                pred4 = double_difference(z4) @ readout.T
                record(f"teacher_flow{w}",pred1,pred4,False)
            # Reconstruct the unscaled mean RNA contrast independently from the other six donors.
            template = np.empty((2,2,2,len(cols)))
            for h,a,t in np.ndindex(2,2,2):
                tr = np.flatnonzero((unit != person) & (history == h) & (action == a) & (stage == t+1))
                if len(tr) != 6 or len(np.unique(unit[tr])) != 6:
                    raise ValueError("Training template lacks a complete set of other donors")
                template[h,a,t] = y[np.ix_(tr,gg[cols])].mean(0,dtype=float)
            np.testing.assert_allclose(template,f["mean"][:,:,1:][...,cols])
            t1,t4 = double_difference(template)
            o1,o4 = double_difference(f["z_flow4_open"][0]) @ readout.T
            for name,candidate,prior in (("interaction_at4",t4,o4),
                                         ("interaction_cut_to4",t4-t1,o4-o1)):
                outside = candidate - u @ (u.T @ candidate)
                held_outside = q[name] - projections[name]
                mean_dot = float(outside @ held_outside) / len(cols)
                unmodified = average_square(prior - q[name])
                corrected = average_square(prior + outside - q[name])
                zero_outside = average_square(held_outside)
                template_outside = average_square(outside - held_outside)
                delta = corrected - unmodified
                np.testing.assert_allclose(delta,template_outside-zero_outside,atol=1e-12)
                np.testing.assert_allclose(delta,average_square(outside)-2*mean_dot,atol=1e-12)
                details["metrics"][name]["outside_template"] = dict(
                    open_mse=unmodified, corrected_mse=corrected, corrected_minus_open_mse=delta,
                    outside_vs_zero_mse=zero_outside, outside_vs_template_mse=template_outside,
                    outside_template_energy=average_square(outside), mean_outside_product=mean_dot,
                    outside_dot=float(outside @ held_outside))
            donors[person] = details
    if set(donors) != set(unit) or len(donors) != 7:
        raise ValueError("All seven single-donor holdouts must be available")
    macro = {}
    for (name, method), contributions in per_method.items():
        entry = macro.setdefault(name, {})
        parts = {key:float(np.mean([d[key] for d in contributions])) for key in contributions[0]}
        entry.setdefault("method_mse",{})[method] = parts
        entry.setdefault("method_rmse",{})[method] = float(np.sqrt(parts["total"]))
    for name, entry in macro.items():
        for key in ("zero_prediction","outside_floor","signal_in_readout"):
            entry[key+"_mse"] = float(np.mean([d["metrics"][name][key] for d in donors.values()]))
        denom = entry["zero_prediction_mse"]
        entry["outside_fraction_of_measured_energy"] = entry["outside_floor_mse"]/denom if denom else None
        entry["oracle_rmse"] = float(np.sqrt(entry["outside_floor_mse"]))
        corrected = [d["metrics"][name]["outside_template"] for d in donors.values()]
        entry["outside_template"] = {k:float(np.mean([d[k] for d in corrected]))
                                     for k in corrected[0] if k != "outside_dot"}
        entry["outside_template"]["donors_improved"] = sum(d["corrected_minus_open_mse"]<0 for d in corrected)
        entry["outside_template"]["corrected_rmse"] = float(np.sqrt(entry["outside_template"]["corrected_mse"]))
    report = dict(heldout_scheme="held1 only, equal donor weights, log1p FPKM", macro=macro, donors=donors,
                  meaning="The projection uses the held target to find its closest representable contrast: "
                          "a diagnostic lower bound on MSE, not an independently deployable model. The "
                          "perpendicular floor is specific to the frozen readout and scored genes. In-space "
                          "error is representable in principle, not necessarily forecastable from permitted inputs. "
                          "Teacher directly encodes all measured 1 h genes, then propagates the unchanged "
                          "shared recovery field; its change compares decoded 4 h minus decoded 1 h against "
                          "measured 4 h minus measured 1 h, exactly as for open/obs15. Subtracting raw 1 h "
                          "from both teacher forecast and target would instead reproduce its endpoint error. "
                          "The outside correction adds the other six donors' mean contrast projected into the "
                          "orthogonal complement, with coefficient fixed at one. A negative corrected-minus-open "
                          "MSE indicates a useful transferable component. Positive mean product alone does not "
                          "guarantee lower error or identify the remaining variance as measurement noise.")
    (out/"oracle.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(out/"oracle.json")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True,help="Existing acute run containing held1_fold*.npz")
    args=parser.parse_args()
    main(args.panel,args.out)
