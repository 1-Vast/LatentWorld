"""Sensitivity if the short-boundary compact fit was still overtrained."""
import argparse
import json
from audit import (
    HERE,
    DOMAINS,
    SEEDS,
    CompactPopulationPredictor,
    clock,
    compact_predictions,
    dump,
    extra_path,
    np,
    sha,
)


def run(stage):
    main = json.loads((HERE / "frozen.json").read_bytes())
    selected = {}
    for n in DOMAINS:
        tr, _, x, g, t, genes = clock.dataset(n, "dev" if stage == "develop" else "test")
        if stage == "develop":
            dev = {k: [] for k in (1, 5, 10, 25, 50, 100, 300, 600)}
            for a in main["domains"][n]["compact"]:
                dev[a["steps"]].append(a["dev"])
            for k in (1, 5, 10, 25):
                for seed in SEEDS:
                    m = CompactPopulationPredictor.fit(
                        tr, np.diff(t), feature_names=genes.tolist(), rank=16, steps=k, seed=seed
                    )
                    y = compact_predictions(m, x, t, genes)
                    checkpoint = extra_path(f"compact/{n}-{seed}-{k}.pt")
                    if checkpoint:
                        m.save(checkpoint)
                        np.savez_compressed(checkpoint.with_suffix(".npz"), development=y)
                    dev[k].append(clock.scores(y, x, t, g)["macro"])
            selected[n] = dict(dev=dev, budget=min(dev, key=lambda k: np.mean(dev[k])))
        else:
            f = json.loads((HERE / "early-frozen.json").read_bytes())
            assert f["protocol_sha"] == sha(HERE / "COMPACT-BUDGET.md")
            k = f["choices"][n]["budget"]
            selected[n] = {}
            for seed in SEEDS:
                m = CompactPopulationPredictor.fit(
                    tr, np.diff(t), feature_names=genes.tolist(), rank=16, steps=k, seed=seed
                )
                y = compact_predictions(m, x, t, genes)
                checkpoint = extra_path(f"compact-selected/{n}-{seed}-{k}.pt")
                if checkpoint:
                    m.save(checkpoint)
                    np.savez_compressed(checkpoint.with_suffix(".npz"), held=y)
                selected[n][seed] = clock.scores(y, x, t, g)
    if stage == "develop":
        dump("early-frozen.json", dict(protocol_sha=sha(HERE / "COMPACT-BUDGET.md"), choices=selected))
        print({k: v["budget"] for k, v in selected.items()})
    else:
        dump("early-held.json", dict(frozen_sha=sha(HERE / "early-frozen.json"), scores=selected))
        print({n: [v["macro"] for v in s.values()] for n, s in selected.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("develop", "held"))
    run(parser.parse_args().stage)
