"""Pool fixed-gene repeat and prediction tests across five jointly held-out cultures."""

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

from audit_model_axes import aligned_plates


ALPHA = .05
STAGES = (0, 24)
METRICS = ("repeat_excess", "prediction_excess", "mse_gain_over_zero",
           "mse_gain_over_stage", "mse_gain_over_clock_sham")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def named_rows(a, rows, slots):
    return np.take_along_axis(a[rows], slots[..., None], axis=1)


def match_tables(left, right, assignments):
    n = left.shape[1]
    pairing = np.einsum("aig,ajg->aijg", left, right)
    # A contrast to the average of all alternative partners for each pairing.
    return n / (n - 1) * (pairing[:, np.arange(n), assignments].mean(axis=2)
                          - pairing.mean(axis=(1, 2))[:, None])


def score_block(q, ref, rows, x_slots, m_slots, plates):
    stage = int(q["stage"][rows[0]])
    x = named_rows(q["origin_plates"], rows, x_slots)
    m = named_rows(q["mid_plates"], rows, m_slots)
    delta = named_rows(q["plate_pred24"], rows, x_slots) - x
    drift = named_rows(q["plate_drift24"], rows, x_slots)
    extra = named_rows(q["plate_extra24"], rows, x_slots)
    if not np.allclose(delta, drift + extra, rtol=0, atol=1e-10):
        raise ValueError("Exported 24 h prediction does not reconcile with drift and extra change")
    actual = m.mean(axis=1, keepdims=True) - x[:, ::-1]
    stage_drift = ref[stage + 1] - ref[stage]
    assignments = np.array(list(itertools.permutations(range(len(rows)))))
    rep_left = np.stack((m[:, 0] - x[:, 0], m[:, 0] - x[:, 1]))
    rep_right = np.stack((m[:, 1] - x[:, 1], m[:, 1] - x[:, 0]))
    repeat = match_tables(rep_left, rep_right, assignments)
    pred = match_tables(extra.swapaxes(0, 1), actual.swapaxes(0, 1), assignments)
    mse = np.mean((actual - delta) ** 2, axis=(0, 1))
    gains = {k: np.mean((actual - baseline) ** 2, axis=(0, 1)) - mse
             for k, baseline in zip(METRICS[2:], (0.0, stage_drift, drift))}
    return dict(info=dict(culture=str(q["groups"][rows[0]]), start_h=int(q["start_hours"][rows[0]]),
                          plate_ids=plates, donors=q["donors"][rows].tolist(), ids=q["ids"][rows].tolist()),
                repeat=repeat, pred=pred, effects=dict(repeat_excess=repeat[:, 0].mean(axis=0),
                                                     prediction_excess=pred[:, 0].mean(axis=0), **gains))


def validate(args):
    split = json.loads(args.split.read_text(encoding="utf-8"))
    held = sorted(split["held"])
    if len(set(held)) != 5 or len(held) != 5:
        raise ValueError("Expected five distinct preregistered held cultures")
    panel_hash = digest(args.panel)
    with np.load(args.panel, allow_pickle=False) as panel:
        donor_by_id = dict(zip(panel["ids"], panel["donor_ids"]))
        culture_by_id = dict(zip(panel["ids"], panel["culture_ids"]))
        plates_by_id = dict(zip(panel["ids"], panel["plate_ids"]))
        if panel["times"][:2].tolist() != list(STAGES):
            raise ValueError("Raw panel does not use the prespecified 0 and 24 h start times")
    model, common, sources, blocks, seen_donors, seen_plates = None, None, {}, [], set(), set()
    for culture in held:
        folder = args.model_runs / "cuomo" / culture
        lock_file, model_file, test_file = (folder / name for name in ("freeze.json", "open_model.npz", "test.npz"))
        lock = json.loads(lock_file.read_text(encoding="utf-8"))
        hashes = {str(p): digest(p) for p in (lock_file, model_file, test_file)}
        sources.update(hashes)
        if (lock["reserved"] != held or lock["panel_sha256"] != panel_hash
                or lock["artifacts"]["open_model.npz"] != hashes[str(model_file)]):
            raise ValueError(f"Run provenance does not match the frozen joint holdout for {culture}")
        roles = {key: set(values) for key, values in lock["roles"].items()}
        if any(culture_by_id[i] in held for key in ("train", "dev") for i in roles[key]):
            raise ValueError("A reserved culture occurs in a fitting role")
        if {culture_by_id[i] for i in roles["test"]} != {culture}:
            raise ValueError(f"Wrong test culture in {folder}")
        test_donors = {donor_by_id[i] for i in roles["test"]}
        train_donors = {donor_by_id[i] for i in roles["train"] | roles["dev"]}
        if test_donors & (seen_donors | train_donors):
            raise ValueError("Held cultures share a donor with one another or with a fitting role")
        seen_donors.update(test_donors)
        current = arrays(model_file)
        settings = (roles["train"], roles["dev"], lock["features"], lock["settings"]["open"])
        if model is None:
            model, common = current, settings
        elif (settings != common or model.keys() != current.keys()
              or not all(np.allclose(current[k], model[k], rtol=0, atol=1e-12) for k in model)):
            raise ValueError("Expected a common train/development split, configuration and fitted model")
        q = arrays(test_file)
        genes = q["genes"].tolist()
        supplied_ids = set(q["ids"])
        feature_hash = hashlib.sha256("\n".join(genes).encode()).hexdigest()
        if (genes != lock["features"] or len(set(genes)) != 64 or supplied_ids != roles["test"]
                or feature_hash != lock["feature_sha256"] or set(q["start_hours"]) != set(STAGES)):
            raise ValueError(f"Wrong held rows or fixed 64-gene list in {test_file}")
        culture_plates = set()
        for stage, start in enumerate(STAGES):
            rows = np.flatnonzero(q["start_hours"] == start)
            ids = q["ids"][rows]
            if (not len(rows) or not np.all(q["stage"][rows] == stage)
                    or set(q["groups"][rows]) != {culture} or len(set(ids)) != len(ids)
                    or q["donors"][rows].tolist() != [donor_by_id[i] for i in ids]):
                raise ValueError(f"Wrong stage or donor IDs in {test_file}")
            for key, time in (("origin_plate_ids", stage), ("mid_plate_ids", stage + 1)):
                if not np.array_equal(q[key][rows], np.array([plates_by_id[i][time] for i in ids])):
                    raise ValueError(f"Exported {key} disagree with the physical panel")
            for plates, idx, x_slots, m_slots in aligned_plates(q, rows):
                blocks.append(score_block(q, model["reference"], idx, x_slots, m_slots, plates))
                culture_plates.update(plates)
        if culture_plates & seen_plates:
            raise ValueError("Held cultures share a physical measurement plate")
        seen_plates.update(culture_plates)
    return genes, blocks, held, sources, panel_hash


def score_stage(blocks, rng, permutations, family_size):
    cultures = sorted({b["info"]["culture"] for b in blocks})
    if not cultures:
        raise ValueError("No valid same-layout donors for the prespecified stage")
    n_culture = {c: sum(len(b["info"]["ids"]) for b in blocks if b["info"]["culture"] == c) for c in cultures}
    n_gene = len(blocks[0]["effects"]["repeat_excess"])
    culture_effects = np.zeros((len(cultures), len(METRICS), n_gene))
    observed = np.zeros((2, 2, n_gene))
    null = np.zeros((2, 2, permutations, n_gene))
    for b in blocks:
        c = b["info"]["culture"]
        w = len(b["info"]["ids"]) / n_culture[c]
        culture_effects[cultures.index(c)] += w * np.array([b["effects"][k] for k in METRICS])
        picks = rng.integers(b["repeat"].shape[1], size=permutations)
        for i, metric in enumerate(("repeat", "pred")):
            observed[i] += w / len(cultures) * b[metric][:, 0]
            null[i] += w / len(cultures) * b[metric][:, picks]
    p_orientation = (1 + (null >= observed[:, :, None] - 1e-12).sum(axis=2)) / (permutations + 1)
    p = np.minimum(1.0, 2 * p_orientation.min(axis=1))
    target_tail = ALPHA / (family_size * 2)
    null_threshold = np.quantile(null, 1 - target_tail, axis=2, method="higher")
    resamples = np.array(list(itertools.product(range(len(cultures)), repeat=len(cultures))))
    interval = np.quantile(culture_effects[resamples].mean(axis=1), [.025, .975], axis=0)
    return dict(culture_count=len(cultures), culture_sizes=n_culture,
                n_donors=sum(n_culture.values()), n_layouts=len(blocks),
                exact_joint_assignments=math.prod(b["repeat"].shape[1] for b in blocks),
                layout_manifest=[b["info"] for b in blocks], p=p, p_joint=p.max(axis=0),
                p_orientation=p_orientation, null_threshold=null_threshold,
                effects=culture_effects.mean(axis=0), culture_effects=culture_effects, interval=interval)


def holm(values):
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    return adjusted


def analyze(args):
    genes, blocks, held, source_hashes, panel_hash = validate(args)
    rng = np.random.default_rng(args.seed)
    family_size = len(genes) * len(STAGES)
    results = [score_stage([b for b in blocks if b["info"]["start_h"] == start], rng,
                           args.permutations, family_size) for start in STAGES]
    adj = holm(np.concatenate([r["p_joint"] for r in results])).reshape(len(STAGES), len(genes))
    stages = {}
    for step, (start, r) in enumerate(zip(STAGES, results)):
        table = []
        for i, gene in enumerate(genes):
            effects = dict(zip(METRICS, r["effects"][:, i].tolist()))
            passing = bool(adj[step, i] <= ALPHA and effects["repeat_excess"] > 0
                           and effects["prediction_excess"] > 0)
            useful = passing and all(effects[k] > 0 for k in METRICS[-2:])
            table.append(dict(gene=gene, **effects, p_repeat=float(r["p"][0, i]), p_prediction=float(r["p"][1, i]),
                              p_orientation=r["p_orientation"][:, :, i].tolist(), p_joint=float(r["p_joint"][i]),
                              p_holm=float(adj[step, i]), passes_pair_test=passing, passes_mse_gate=useful,
                              paired_effect_range95=dict(zip(METRICS, r["interval"][:, :, i].T.tolist())),
                              first_step_null_threshold_each_orientation=r["null_threshold"][:, :, i].tolist()))
        stage_meta = {k: r[k] for k in ("culture_count", "culture_sizes", "n_donors", "n_layouts",
                                      "exact_joint_assignments", "layout_manifest")}
        stages[str(start)] = dict(**stage_meta, results=table,
                                  paired_genes=[row["gene"] for row in table if row["passes_pair_test"]],
                                  mse_gate_genes=[row["gene"] for row in table if row["passes_mse_gate"]])
    return dict(panel_sha256=panel_hash, split_sha256=digest(args.split), sources=source_hashes, held_cultures=held,
                genes=genes, seed=args.seed, permutations=args.permutations, family_size=family_size,
                permutation_p_resolution=1 / (args.permutations + 1),
                min_p_after_orientation_correction=2 / (args.permutations + 1),
                min_possible_holm_p=2 * family_size / (args.permutations + 1), holm_first_threshold=ALPHA / family_size,
                stats_orientation_order=["repeat", "prediction"], stages=stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-runs", type=Path, required=True)
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=49999)
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args()
    if 2 / (args.permutations + 1) > ALPHA / (2 * 64):
        parser.error("Too few permutations to reach the first family-wise threshold")
    result = analyze(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for start, r in result["stages"].items():
        print(f'{start} h: {r["culture_count"]} cultures, {r["n_donors"]} donors; '
              f'{len(r["paired_genes"])} corrected genes, {len(r["mse_gate_genes"])} also improve both MSE controls')


if __name__ == "__main__":
    main()
