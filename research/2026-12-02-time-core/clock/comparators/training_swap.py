"""Supplement after auditing the original cross-experiment swaps.

Twenty fixed seeds 707 through 726 independently reorder the *training*
correspondences at each later stage, within the actual experiment / pool.
Train the frozen deployed method with unchanged rank, weights and times.
All permutations are returned, including singletons or repeated donors.
"""
import numpy as np
from audit import DOMAINS, PhysicalTimeTransition, clock, dump, extra_path, physical_labels, swaps


def main():
    summary = {}
    for name in DOMAINS:
        tr, groups, x, held, t, genes = clock.dataset(name, "test")
        block, donor = physical_labels(name, "train")
        trials = []
        for seed in range(707, 727):
            rng = np.random.default_rng(seed)
            broken = tr.copy()
            by_stage = []
            for j in range(1, len(t)):
                perm = np.arange(len(tr))
                for batch in np.unique(block):
                    ids = rng.permutation(np.flatnonzero(block == batch))
                    perm[ids] = np.roll(ids, 1)
                broken[:, j] = tr[perm, j]
                meta = swaps(perm, block, donor)
                assert meta["other_block"] == 0
                by_stage.append(meta)
            model = PhysicalTimeTransition.fit(
                broken, t, feature_names=genes.tolist(), condition_id=name, group_ids=groups
            )

            def forecast(q, i, j):
                state = model.initial_state(q, condition_id=name, feature_names=genes, start_hours=t[i])
                return model.rollout(state, np.diff(t[i : j + 1]))[0][:, -1]

            pred = clock.predict(x,t,forecast)
            checkpoint = extra_path(f"swap/{name}-{seed}.pt")
            if checkpoint:
                model.save(checkpoint)
                np.savez_compressed(checkpoint.with_suffix(".npz"), held=pred)
            values = clock.scores(pred, x, t, held)
            trials.append(
                dict(seed=seed, macro=values["macro"], horizon=values["horizon"], stage_audit=by_stage)
            )
        err = [u["macro"] for u in trials]
        summary[name] = dict(trials=trials, median=float(np.median(err)), range=[min(err), max(err)])
    dump("within-experiment-training.json", summary)
    print({k: (v["median"], v["range"]) for k, v in summary.items()})


if __name__ == "__main__":
    main()
