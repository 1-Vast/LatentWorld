"""Independently re-aggregate archived arrays and replay all model selections."""
from dataclasses import asdict, replace
import json

import numpy as np

from develop import CHANGES, DAYS, FIELD, HERE, PANELS, RESEARCH, RIDGE, Options, digest, dump, fit
from develop import fingerprints, split_panel
from score import OLD_WORLD, bridge, forecasts


def rescore(pred, actual, groups):
    distance = np.linalg.norm(pred - actual, axis=-1) / np.sqrt(actual.shape[-1])
    by_group = {g: distance[groups == g].mean(axis=0) for g in np.unique(groups)}
    by_step = np.stack(list(by_group.values())).mean(0)
    return by_group, by_step, by_step.mean()


def check_report(pred, actual, groups, ref):
    bg, bs, mean = rescore(pred, actual, groups)
    for k in bg:
        np.testing.assert_allclose(bg[k], ref["by_group"][k], atol=1e-12, rtol=0)
    np.testing.assert_allclose(bs, ref["by_step"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(mean, ref["mean"], atol=1e-12, rtol=0)
    return mean


def world_comparison(rows, groups, actual):
    arms = {"old_probe": (OLD_WORLD, "probe_16_open"),
            "old_paired": (FIELD.parent / "neural", "paired"),
            "old_anchor25": (FIELD.parent / "neural", "anchor25"),
            "old_unpaired": (FIELD.parent / "neural", "unpaired")}
    result = {}
    for name, (folder, key) in arms.items():
        values = {}
        for seed in (7, 17, 29):
            path = folder / f"predictions-{seed}.npz"
            with np.load(path) as archive:
                np.testing.assert_array_equal(rows, archive["test_panel_rows"])
                pred = np.add.reduce(archive[key], axis=1, dtype=float) / archive[key].shape[1]
            sq = (pred - actual) ** 2
            bg = {g: np.sqrt(sq[groups == g].sum() / sq[groups == g].size).item()
                  for g in np.unique(groups)}
            values[seed] = dict(by_group=bg, macro=float(np.mean(list(bg.values()))),
                                relative_file=str(path.relative_to(RESEARCH)).replace("\\", "/"),
                                archive_sha256=digest(path))
        average = {g: float(np.mean([v["by_group"][g] for v in values.values()])) for g in np.unique(groups)}
        result[name] = dict(seeds=values, by_group=average, macro=float(np.mean(list(average.values()))))
    return result


def main():
    dev = json.loads((HERE / "development.json").read_text(encoding="utf8"))
    scores = json.loads((HERE / "scores.json").read_text(encoding="utf8"))
    assert dev["fingerprints"] == fingerprints()
    for tag, path in [("archive_sha256", "predictions.npz"), ("code_sha256", "score.py"),
                      ("holdout_plan_sha256", "HOLDOUT.md"), ("freeze_sha256", "development.json")]:
        assert scores[tag] == digest(HERE / path)
    assert dev["prediction_sha256"] == digest(HERE / "development_predictions.npz")
    for file, checksum in scores["prior_files"].items():
        assert digest(RESEARCH / file) == checksum
    opts = {"R0": Options()}
    objective, replay_err = {}, []
    with np.load(HERE / "development_predictions.npz") as da, np.load(HERE / "predictions.npz") as ha:
        for label, data in dev["scores"].items():
            n = int(label[1:])
            if n:
                rec = dev["rounds"][n - 1]
                parent = rec["parent"]
                opts[label] = replace(opts[parent], **CHANGES[n-1])
                assert rec["options"] == asdict(opts[label])
            for name, path in PANELS.items():
                h, units, _, labels, tr, val, test = split_panel(path, name)
                key = lambda k: name + "_" + k
                expected = da[key(label)]
                m = fit(h[tr], DAYS[name], RIDGE[name], opts[label], labels[tr])
                replay_err.append(np.max(abs(m.path(h[val, 0])[0] - expected)).item())
                assert not np.any(test & (tr | val))
                np.testing.assert_array_equal(da[key("rows")], np.flatnonzero(val))
                np.testing.assert_array_equal(da[key("train")], np.flatnonzero(tr))
                check_report(expected, h[val, 1:], (labels if name == "Cuomo" else units)[val], data[name])
            objective[label] = np.mean([data[key]["mean"] / dev["scores"]["R0"][key]["mean"] for key in PANELS])
        current = "R0"
        for rec in dev["rounds"]:
            label = rec["round"]
            assert rec["parent"] == current and rec["accepted"] == (objective[label] < objective[current])
            np.testing.assert_allclose([rec["before"], rec["after"]], [objective[current], objective[label]],
                                       atol=1e-12, rtol=0)
            if rec["accepted"]:
                current = label
        assert current == scores["selected"] == dev["selected"] and len(dev["rounds"]) == 10
        for name, path in PANELS.items():
            h, units, _, labels, tr, val, test = split_panel(path, name)
            key = lambda k: name + "_" + k
            group, obs, actual = units[test], h[test, 0], h[test, 1:]
            np.testing.assert_array_equal(ha[key("rows")], np.flatnonzero(test))
            np.testing.assert_array_equal(ha[key("training_rows")], np.flatnonzero(tr | val))
            np.testing.assert_array_equal(ha[key("actual")], actual)
            m = fit(h[tr | val], DAYS[name], RIDGE[name], opts[current], labels[tr | val])
            predicted, controls = forecasts(m, obs, group)
            predicted["real_middle"] = m.path(obs, reset=actual[:, -2])[0]
            predicted["wrong_real_middle"] = m.path(obs, reset=actual[:, -2], order=controls["order"])[0]
            for k, a in {**predicted, **controls}.items():
                replay_err.append(np.max(abs(ha[key(k)] - a)).item())
            for arm, ref in scores["groups"][name].items():
                check_report(ha[key(arm)], actual, group, ref)
        _, re_bridge, _ = bridge(opts[current])
        for k in scores["bridge"]:
            ref = ha["Bridge_" + k]
            replay_err.append(np.max(abs(re_bridge[k] - ref)).item())
            for g, expected in scores["bridge"][k].items():
                idx = ha["Bridge_groups"] == g
                diff = (ref - ha["Bridge_actual"])[idx]
                value = np.linalg.norm(diff) / np.sqrt(diff.size)
                np.testing.assert_allclose(value, expected, atol=1e-12, rtol=0)
        comparison = world_comparison(ha["Bridge_rows"], ha["Bridge_groups"], ha["Bridge_actual"])
    assert max(replay_err) <= 1e-11
    output = dict(development_models_retrained=22, frozen_panel_models_retrained=2,
                  bridge_checked=True, max_absolute_prediction_replay_error=max(replay_err),
                  all_macro_and_group_metrics_checked=True, neural_reference=comparison)
    dump(HERE / "verification.json", output)
    print("max absolute replay error", max(replay_err))
    for arm, rec in comparison.items():
        print(arm, [round(v["macro"], 6) for v in rec["seeds"].values()], rec["macro"])


if __name__ == "__main__":
    main()
