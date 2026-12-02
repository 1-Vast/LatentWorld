"""Independent relative-ridge normal equations, deployment replay and group/horizon audit."""
import json
import os
from pathlib import Path
import numpy as np
from audit import (
    HERE,
    DOMAINS,
    SEEDS,
    CompactPopulationPredictor,
    PhysicalTimeTransition,
    clock,
    compact_predictions,
    external_json_matches,
    physical_labels,
    sha,
)


def primal(train, groups, x, t, spec):
    gain, alpha, weighted = spec
    w = np.ones(len(groups))
    if weighted:
        w = np.array([1 / np.sum(groups == g) for g in groups])
    w = w * len(w) / w.sum()
    m = np.average(train, axis=0, weights=w)
    out = []
    for i, j in clock.pairs(t):
        src = train[:, i] - m[i]
        dst = train[:, j] - m[j] - gain * src
        sd = np.sqrt(np.average(src**2, axis=0, weights=w)).clip(0.05) * np.sqrt(train.shape[-1])
        design = src / sd
        coef = np.linalg.solve(
            (design * w[:, None]).T @ design + alpha * np.eye(design.shape[1]),
            (design * w[:, None]).T @ dst,
        )
        base = x[:, i] - m[i]
        out.append(m[j] + gain * base + (base / sd) @ coef)
    return np.stack(out, 1)


def replay_extra(folder,name,cfg,x,t,genes,targets):
    dev = clock.dataset(name,"dev")[2]
    errors = []
    for kind,source,key in (("compact",dev,"development"),("compact-selected",x,"held")):
        checkpoints = list((folder/kind).glob(f"{name}-*.pt"))
        assert len(checkpoints) == (16 if kind=="compact" else 2)
        for p in checkpoints:
            m = CompactPopulationPredictor.load(p)
            with np.load(p.with_suffix(".npz")) as expected:
                errors.append(np.max(abs(compact_predictions(m,source,t,genes)-expected[key])).item())
    for p in [folder/"physical"/f"{name}.pt",*[folder/"swap"/f"{name}-{i}.pt" for i in range(707,727)]]:
        m=CompactPopulationPredictor.load(p)
        def forecast(q,i,j):
            state=m.initial_state(q,condition_id=name,feature_names=genes,start_hours=t[i])
            return m.readout(m.step(state,t[j]-t[i]))
        pred=clock.predict(x,t,forecast)
        if p.parent.name=="physical":
            expected=targets[f"{name}_production"]
        else:
            with np.load(p.with_suffix(".npz")) as recorded:
                expected=recorded["held"]
        errors.append(abs(pred-expected).max().item())
    for label in ("level","delta","matched"):
        gain,alpha,weighted=cfg["selected"][label]["key"]
        with np.load(folder/"ridge"/f"{name}-{int(weighted)}.npz") as a:
            def forecast(q,i,j):
                centered=q-a["means"][i]
                query=centered/a["scale"][i]/np.sqrt(centered.shape[-1])
                weights=(query@a[f"projection_{i}"])/(a[f"eigenvalues_{i}"]+alpha)
                return a["means"][j]+gain*centered+weights@(a[f"response_{i}_{j}"]-gain*a[f"source_{i}"])
            errors.append(np.max(abs(clock.predict(x,t,forecast)-targets[f"{name}_{label}"])).item())
    assert max(errors)<1e-6
    return len(errors),max(errors)


def main():
    f = json.loads((HERE / "frozen.json").read_bytes())
    scores = json.loads((HERE / "results.json").read_bytes())
    assert scores["frozen_sha"] == sha(HERE / "frozen.json") and f["protocol_sha"] == sha(
        HERE / "PROTOCOL.md"
    )
    assert external_json_matches(HERE.parent / "development.json",f["parent_development_sha"])
    assert external_json_matches(clock.SPLITS,f["splits_sha"]) and sha(clock.DATA)==f["data_sha"]
    archive = np.load(HERE / "predictions.npz")
    score_diff = primal_diff = compact_diff = production_diff = 0.0
    families = 0
    extra_count=0
    extra_diff=0.
    for name in DOMAINS:
        tr, tg, x, g, t, genes = clock.dataset(name, "test")
        cfg = f["domains"][name]
        if os.environ.get("LCW_MODEL_ARCHIVE"):
            count,diff=replay_extra(Path(os.environ["LCW_MODEL_ARCHIVE"]),name,cfg,x,t,genes,archive)
            extra_count+=count
            extra_diff=max(extra_diff,diff)
        budgets = sorted({v["steps"] for v in cfg["compact"]})
        assert cfg["compact_budget"] == min(
            budgets, key=lambda b: np.mean([v["dev"] for v in cfg["compact"] if v["steps"] == b])
        )
        for label in ("level", "delta", "matched"):
            computed = primal(tr, tg, x, t, cfg["selected"][label]["key"])
            primal_diff = max(primal_diff, float(abs(computed - archive[f"{name}_{label}"]).max()))
        for seed in SEEDS:
            model = CompactPopulationPredictor.load(HERE / f"{name}-{seed}.pt")
            v = compact_predictions(model, x, t, genes)
            compact_diff = max(compact_diff, float(abs(v - archive[f"{name}_compact_{seed}"]).max()))
        model = PhysicalTimeTransition.fit(
            tr, t, feature_names=genes.tolist(), condition_id=name, group_ids=tg
        )
        horizons = []
        for i, j in clock.pairs(t):
            start = model.initial_state(
                x[:, i], condition_id=name, feature_names=genes, start_hours=t[i]
            )
            # Equivalent single advance, in a separate path from the original multi-segment rollout.
            direct = model.readout(model.step(start, t[j] - t[i]))
            horizons.append(direct)
        production_diff = max(
            production_diff, float(abs(np.stack(horizons, 1) - archive[name + "_production"]).max())
        )
        block, _ = physical_labels(name, "test")
        perm = np.roll(np.arange(len(x)), 1)
        assert (
            int(np.sum(block != block[perm]))
            == scores["diagnostics"][name]["parent_test_roll"]["other_block"]
        )
        assert scores["diagnostics"][name]["same_block_test_roll"]["other_block"] == 0
        assert scores["diagnostics"][name]["production_research_difference"] < 1e-8
        pairs = clock.pairs(t)
        for label, reported in scores["metrics"][name].items():
            pred = archive[f"{name}_{label}"].astype(float)
            stage_scores = []
            for lag in range(1, len(t)):
                columns = [k for k, (i, j) in enumerate(pairs) if j - i == lag]
                group_scores = []
                for group in sorted(set(g)):
                    ids = np.flatnonzero(g == group)
                    e = [
                        np.linalg.norm(pred[row, c] - x[row, pairs[c][1]]) / np.sqrt(x.shape[-1])
                        for row in ids
                        for c in columns
                    ]
                    group_scores.append(np.mean(e))
                stage_scores.append(np.mean(group_scores))
            score_diff = max(
                score_diff,
                float(np.max(abs(np.array(stage_scores) - reported["horizon"]))),
                float(abs(np.mean(stage_scores) - reported["macro"])),
            )
            families += 1
    assert max(score_diff, primal_diff, production_diff, compact_diff) < 1e-6
    print(
        json.dumps(
            dict(
                families=families,
                metric_max_difference=score_diff,
                ridge_primal_max_difference=primal_diff,
                compact_reload_max_difference=compact_diff,
                production_cumulative_max_difference=production_diff,
                extra_artifacts_checked=extra_count,
                extra_artifact_max_difference=extra_diff,
            )
        )
    )


if __name__ == "__main__":
    main()
