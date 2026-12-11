"""Independently replay frozen source decoders, measured mouse pools and saved states."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np


def check(path, source_fold, result):
    meta = json.loads(Path(__file__).with_name("source_manifest.json").read_text())
    report = json.loads((result / "scores.json").read_text())
    cover = report["coverage"]
    q = float(report["retention_36d"])
    errors, states, scores = [], set(), 0
    with np.load(path, allow_pickle=False) as obs, np.load(source_fold, allow_pickle=False) as source, \
            np.load(result / "predictions.npz", allow_pickle=False) as archive:
        n = obs["counts"]
        x = np.log1p(n.astype(float) * 10000 / n.sum(1, keepdims=True))
        target = {(m, int(d), str(s)): j for j, (m, d, s) in enumerate(zip(obs["model"], obs["day"], obs["stage"]))}
        pos = {str(g): i for i, g in enumerate(obs["section_gsm"])}
        for j, (model, mouse) in enumerate(zip(obs["model"], obs["mouse"])):
            gsms = [r["gsm"] for r in meta["sections"] if r["model"] == model and r["mouse"] == mouse]
            assert len(gsms) == 2
            np.testing.assert_array_equal(n[j], obs["section_counts"][[pos[g] for g in gsms]].sum(0))
        symbols = obs["gene_symbols"].tolist()
        counts = Counter(symbols)
        unique = {k: i for i, k in enumerate(symbols) if counts[k] == 1 and k}
        src_ins = source["input_genes"].tolist()
        src_out = source["output_genes"].tolist()
        for row in report["scores"]:
            model, name = row["model"], row["representation"]
            stage_indices = {int(s[1]): (day, i) for (m, day, s), i in target.items() if m == model and s != "TC"}
            a, b = [next(k for k, (day, _) in stage_indices.items() if day == t) for t in (row["from"], row["to"])]
            k0, ka, kb = [stage_indices[k][1] for k in (0, a, b)]
            if name == "full_rna":
                ix = [unique[g] for g in cover["full_output_symbols"]]
                iy, s_current, decoder = ix, x[ka, ix] - x[k0, ix], None
            else:
                sin = [i for i, g in enumerate(src_ins) if g in unique]
                sout = [src_out.index(g) for g in cover["output_symbols"]]
                ix = [unique[src_ins[i]] for i in sin]
                iy = [unique[src_out[i]] for i in sout]
                s_current = (x[ka, ix] - x[k0, ix]) @ source["axes_" + name][sin]
                decoder = source["decoder_" + name][:, sout]
            prefix = f"{model}__{name}"
            cache_key = f"{prefix}__state_T{a}"
            cached = archive[cache_key]
            errors.append(float(np.max(abs(cached - s_current))))
            states.add(cache_key)
            stepped = cached * q**((row["to"] - row["from"]) / 36)
            future = x[k0, iy] + (stepped if decoder is None else stepped @ decoder)
            key = f"{prefix}__T{a}_T{b}__"
            errors.append(float(np.max(abs(future - archive[key + "source_exponential_flow"]))))
            if (a, b) == (2, 4):
                mid = stage_indices[3][0]
                latent = cached * q**((mid - row["from"]) / 36) * q**((row["to"] - mid) / 36)
                errors.append(float(np.max(abs(latent - stepped))))
            for method, metrics in row["methods"].items():
                future_err = archive[key + method] - x[kb, iy]
                cut_err = archive[key + "cut_estimate"] - x[ka, iy]
                oracle_anchored = (archive[key + method] - x[ka, iy]) - (x[kb, iy] - x[ka, iy])
                recalc = [np.sqrt(np.mean(future_err**2)), np.sqrt(np.mean((future_err - cut_err)**2)),
                          np.sqrt(np.mean(oracle_anchored**2)), np.sqrt(np.mean(cut_err**2)),
                          np.mean(future_err * cut_err)]
                published = [metrics[k] for k in ("endpoint_rmse", "change_rmse", "change_common_measured_cut_rmse",
                                                 "cut_readout_rmse", "endpoint_cut_error_cross_moment")]
                errors.append(float(np.max(abs(np.asarray(recalc) - published))))
                scores += 1
    if len(states) != 28 or scores != 294 or max(errors) > 1e-10:
        raise ValueError("Saved state, biological count, or score replay failed")
    output = {"mice_recalculated": len(n), "saved_states_recalculated": len(states),
              "method_rows_rescored": scores, "maximum_numeric_disagreement": max(errors)}
    (result / "verification.json").write_text(json.dumps(output, indent=2) + "\n")
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("mouse_counts", "source_compression_fold", "results"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(check(a.mouse_counts, a.source_compression_fold, a.results))
