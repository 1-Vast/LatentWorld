"""Train on registered source days and score measured pulse orders on frozen splits."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from feedback import fit, recurrent, simulate
from order import read
from realize import forecasts


def rmse(pred, truth):
    return float(np.sqrt(np.mean((pred - truth)**2)))


def independent_order(root, out, training):
    days = {}
    names = sorted(training)
    for j, held in enumerate(names):
        fname = f"irregular_order_{held}.npz"
        with np.load(root / "irregular" / fname, allow_pickle=False) as f:
            light, times, fir = (f[k] for k in ("light", "time", "weight_direct_fir"))
            model, fit_rec = fit([training[d] for d in names if d != held], fir)
            sig = simulate(light, model)
            old, _ = forecasts(light, fir)
            sig["prior_reduced"] = old["state_4_plus_3_history"]
            sig["prior_direct"] = old["FIR_exact_state"]
            saved = dict(model, light=light, time=times, **{"path_" + k: z for k, z in sig.items()})
            gaps, pairs = {}, []
            for key in sorted(k for k in f.files if k.endswith("_clock")):
                group = key.removesuffix("clock")
                clock, events, expected = (f[group+n] for n in ("clock", "events", "truth"))
                base = np.searchsorted(times, events[:, -1] - 1)
                score = np.searchsorted(times, clock[:, -9:])
                np.testing.assert_array_equal(times[score], events[:, -1, None] + np.arange(1, 10))
                error = {}
                metrics = {}
                for name, y in sig.items():
                    diff = np.diff((y[score] - y[base, None]), axis=0).ravel() * -1
                    if name == "prior_direct":
                        np.testing.assert_allclose(diff, f[group+"contrast_direct_fir"], atol=1e-11)
                    saved[group + name] = diff
                    error[name] = np.mean((diff - expected)**2)
                    metrics[name] = rmse(diff, expected)
                paths = []
                for probe in base + 1:
                    y = simulate(light, model, int(probe))["refit_probe_no_feedback"]
                    paths.append(y[probe+np.arange(1, 10)] - y[probe-1])
                erased = paths[0] - paths[1]
                saved[group+"probe_without_feedback"] = erased
                error["probe_without_feedback"] = np.mean((erased - expected)**2)
                metrics["probe_without_feedback"] = rmse(erased, expected)
                gap = tuple(np.diff(events[0]))
                gaps.setdefault(gap, []).append(error)
                saved.update({group+"actual": expected, group+"events": events, group+"score": score, group+"base": base})
                pairs.append(dict(gap=list(map(int, gap)), events=events.tolist(), rmse=metrics,
                                  prefix_rms=rmse(f[group+"common_prefix"], 0),
                                  observed_rms=rmse(expected, 0)))
        mse = {k: float(np.mean([np.mean([v[k] for v in vals]) for vals in gaps.values()])) for k in error}
        days[held] = dict(mse=mse, pairs=pairs, fit=fit_rec)
        np.savez_compressed(out / f"irregular_{j}.npz", **saved)
    keys = next(iter(days.values()))["mse"]
    summary = {k: float(np.sqrt(np.mean([v["mse"][k] for v in days.values()]))) for k in keys}
    return dict(days=days, rmse_equal_date_equal_gaps=summary)


def pair_order(root, out, model, fir):
    result = {}
    for path in sorted((root / "primary").glob("*_ordered.npz")):
        with np.load(path, allow_pickle=False) as f:
            actual = f["real"]
            y, common = [], []
            archive = dict(actual=actual)
            for i in (0, 1):
                light = f[f"view{i}_light"]
                init, cut, probe = (int(f[f"view{i}_{k}"]) for k in ("init", "cut", "probe"))
                signal = simulate(light, model, probe)
                reference, _ = forecasts(light, fir)
                signal["prior_direct"] = reference["FIR_exact_state"]
                signal["prior_reduced"] = reference["state_4_plus_3_history"]
                y.append({k: s[probe+np.arange(1, len(actual)+1)] - s[probe-1] for k, s in signal.items()})
                core = [model[k] for k in ("A", "b", "C", "D", "Q", "feedback")]
                whole, caches, _ = recurrent(light, *core)
                resumed, _, _ = recurrent(light[cut+1:], *core, initial=caches[cut+1])
                np.testing.assert_allclose(whole[cut+1:], resumed, atol=1e-11, rtol=0)
                common.append(caches[cut+1])
                archive.update({f"view{i}_light": light, f"view{i}_cache": caches[cut+1],
                                f"view{i}_probe": probe, f"view{i}_cut": cut, f"view{i}_init": init})
            np.testing.assert_allclose(common[0], common[1], atol=1e-12, rtol=0)
            diff = {k: z - y[1][k] for k, z in y[0].items()}
            np.testing.assert_allclose(diff["prior_direct"], f["direct_fir"], atol=1e-11)
        result[path.stem] = dict(rmse={k: rmse(z, actual) for k, z in diff.items()},
                                 target_rms=rmse(actual, 0))
        np.savez_compressed(out / path.name, **archive, **diff)
    return result


def transfer(root, out, model, fir):
    rows = {}
    for path in sorted((root / "primary").glob("external_*_v*.npz")):
        with np.load(path, allow_pickle=False) as f:
            light, idx, factual = (f[k] for k in ("light", "order_index", "factual_index"))
            target, ref = f["pair"], f["factual_truth"]
            signal = simulate(light, model)
            old, _ = forecasts(light, fir)
            signal["prior_reduced"] = old["state_4_plus_3_history"]
            signal["prior_direct"] = old["FIR_exact_state"]
            signal["prior_additive"] = f["order_additive"]
            preds = {}
            for k, z in signal.items():
                if k == "prior_additive":
                    vals, change = z, f["additive"]
                else:
                    q = z[idx[:, 1:]] - z[idx[:, :1]]
                    vals, change = q[0] - q[1], z[factual[:, 1:]] - z[factual[:, :1]]
                preds[k] = vals, change
            np.testing.assert_allclose(preds["prior_direct"][0], f["order_direct_fir"], atol=1e-11)
        rows[path.stem] = dict(order_mse={k: rmse(z[0], target)**2 for k, z in preds.items()},
                              factual_mse={k: np.mean((z[1] - ref)**2, axis=0).tolist() for k, z in preds.items()},
                              order_rms=rmse(target, 0))
        np.savez_compressed(out / path.name, light=light, order_index=idx, factual_index=factual, actual=target,
                            factual=ref, **{"order_" + k: z[0] for k, z in preds.items()},
                            **{"factual_" + k: z[1] for k, z in preds.items()})
    return rows


def run(root, source, out):
    out.mkdir(exist_ok=True, parents=True)
    paths = sorted(source.glob("min*.npz"))
    assert len(paths) == 4
    inputs = {p.name: sha256(p.read_bytes()).hexdigest() for p in paths}
    training = {p.stem: read(p) for p in paths}
    irregular = independent_order(root, out, training)
    with np.load(root / "primary" / "weights.npz", allow_pickle=False) as f:
        fir = f["direct_fir"]
    model, fit_rec = fit(list(training.values()), fir)
    np.savez_compressed(out / "pooled_model.npz", **model)
    pair = pair_order(root, out, model, fir)
    external = transfer(root, out, model, fir)
    result = dict(input=inputs, irregular=irregular, pooled_fit=fit_rec, binary=pair, external=external)
    (out / "scores.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "source", "out"):
        parser.add_argument(key, type=Path)
    run(**vars(parser.parse_args()))
