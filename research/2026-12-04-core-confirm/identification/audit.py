"""Replay identity-conditioned optima against direct assignment and audited source splits."""
from pathlib import Path
import json
import numpy as np
from scipy.optimize import linear_sum_assignment
import assignment as a
from pooled import DATA


def brute(cost):
    n = len(cost)
    out = np.zeros_like(cost)
    indices = np.arange(n)
    for i in indices:
        for j in indices:
            rem = cost[np.ix_(indices != i, indices != j)]
            x, y = linear_sum_assignment(rem)
            out[i, j] = cost[i, j] + rem[x, y].sum()
    return out


def main():
    receipt = dict(primary_arrays=0, primary_values=0, replay_max_error=0.,
                   folds_checked=0, files_compared=0, assignment_checks=0,
                   assignment_max_error=0., records={})
    for fold in Path("primary").glob("*.npz"):
        with np.load(fold) as old, np.load(Path("replay")/fold.name) as new:
            assert old.files == new.files
            for key in old:
                assert np.array_equal(old[key], new[key])
                receipt["primary_arrays"] += 1
                receipt["primary_values"] += old[key].size
    assert Path("primary-scores.json").read_bytes() == Path("replay-scores.json").read_bytes()
    for path in Path("uncertainty").rglob("*.json"):
        assert path.read_bytes() == (Path("uncertainty-replay") / path.relative_to("uncertainty")).read_bytes()
        receipt["files_compared"] += 1
    ordinary = a.arm_stats
    model = a.Smooth
    for study in ("cuomo", "jerber"):
        d = np.load(DATA/(study+".npz"))
        groups, donors = d["culture"], d["donor"]
        summary = json.loads(Path(f"uncertainty/{study}/all.json").read_text())
        splits = json.loads(Path(f"uncertainty/{study}/splits.json").read_text())
        audit_rows = []
        saved = Path("weights")/study
        saved.mkdir(parents=True, exist_ok=True)
        def audited(cost, similarity, pi):
            for z in (cost, -cost):
                _, conditional = a.edge_min(z)
                both = brute(z)
                err = float(np.abs(conditional - both).max())
                assert err < 1.e-8
                receipt["assignment_max_error"] = max(err, receipt["assignment_max_error"])
                receipt["assignment_checks"] += int(z.size)
            return ordinary(cost, similarity, pi)
        a.arm_stats = audited
        for test, split in splits.items():
            fit = split["fit"]
            target = np.asarray(split["test"])
            cal = np.concatenate(list(split["calibration"].values()))
            assert not set(donors[fit]) & set(donors[np.r_[target, cal]])
            assert not set(groups[fit]) & set(groups[np.r_[target, cal]])
            assert not set(donors[target]) & set(donors[cal])
            receipt["folds_checked"] += 1
            outputs = {}
            def save_fit(x, y, w, config):
                estimator = model(x, y, w, config)
                n = len(outputs)
                outputs[n] = estimator
                return estimator
            a.Smooth = save_fit
            now = a.measures(d, groups, {test:target}, fit, study, [])[test]
            for j, record in enumerate(now):
                old = summary[test]["test"][j]
                assert record == old
                diag = record["diag"]
                audit_rows.append([diag["active_worst"], diag["row_worst"], diag["random_worst"]])
            state = {f"{n}_{k}":np.asarray(v) for n, fitted in outputs.items() for k,v in vars(fitted).items()}
            np.savez_compressed(saved/f"{test}.npz", **state)
        receipt["records"][study] = dict(n_pools=len(splits), n_tracks=len(groups),
            n_donors=len(np.unique(donors)), n_genes=d["full"].shape[-1], hours=d["hours"].tolist(),
            active_row_random_worst=np.mean(audit_rows, axis=0).tolist())
        a.Smooth = model
    a.arm_stats = ordinary
    a.Smooth = model
    # The additive model is an explicit comparator. Everything except the joint kernel stays fixed.
    def linear_joint(x, y, w, config):
        if config[0] == "radial":
            config = ("linear", config[1])
        return model(x, y, w, config)
    a.Smooth = linear_joint
    for study in ("cuomo", "jerber"):
        a.run(study, Path("additive"))
    Path("verification.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
