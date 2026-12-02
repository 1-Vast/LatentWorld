"""Develop ten nested proposals, retaining only cross-panel improvements."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from transition import CHANGES, Options, fit

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parents[1]
BASE = RESEARCH / "2026-12-01-server-rollout"
FIELD = RESEARCH / "2026-12-02-joint-dynamics/field"
PANELS = {"Cuomo": BASE / "inputs/cuomo.npz",
          "Jerber": RESEARCH / "2026-12-01-partial-observation/intervals/jerber_means.npz"}
RIDGE = {"Cuomo": 10., "Jerber": 1.}
DAYS = {"Cuomo": np.array([0, 1, 2, 3]), "Jerber": np.array([11, 30, 52])}
sys.path.insert(0, str(BASE / "dynamics"))
from run import fixed_baselines, grouped_scores, rollout, split_panel


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def metrics(pred, target, groups):
    by_group = grouped_scores(pred, target, groups)
    macro = np.mean(list(by_group.values()), axis=0)
    return dict(by_group=by_group, by_step=macro.tolist(), mean=float(macro.mean()))


def fingerprints():
    paths = [*PANELS.values(), HERE / "transition.py", HERE / "develop.py", HERE / "PROTOCOL.md",
             BASE / "dynamics/run.py", BASE / "dynamics/successor.py"]
    return {str(p.relative_to(RESEARCH)).replace("\\", "/"): digest(p) for p in paths}


def develop():
    scores, archived = {}, {}
    panes = {n: split_panel(p, n) for n, p in PANELS.items()}
    evidence = fingerprints()
    def evaluate(label, opt):
        scores[label] = {}
        for n, (h, units, _, groups, train, dev, _) in panes.items():
            model = fit(h[train], DAYS[n], RIDGE[n], opt, groups[train])
            pred = model.path(h[dev, 0])[0]
            blocks = (groups if n == "Cuomo" else units)[dev]
            scores[label][n] = metrics(pred, h[dev, 1:], blocks)
            archived[f"{n}_{label}"] = pred
            if label == "R0":
                old = fixed_baselines(h[train], RIDGE[n])["rna_ridge"]
                np.testing.assert_allclose(pred, rollout(old, h[dev, 0], len(DAYS[n])-1),
                                           rtol=0, atol=1e-10)
                archived.update({f"{n}_rows": np.flatnonzero(dev), f"{n}_groups": blocks,
                                 f"{n}_truth": h[dev, 1:], f"{n}_train": np.flatnonzero(train)})
        return float(np.mean([scores[label][n]["mean"] / scores["R0"][n]["mean"] for n in panes]))

    active, options = "R0", Options()
    previous = evaluate("R0", options)
    rounds = []
    for i, change in enumerate(CHANGES, 1):
        tag = f"R{i}"
        updated = replace(options, **change)
        value = evaluate(tag, updated)
        accepted = value < previous
        rounds.append(dict(round=tag, parent=active, change=change, before=previous, after=value,
                           accepted=accepted, options=asdict(updated)))
        if accepted:
            previous, active, options = value, tag, updated
    np.savez_compressed(HERE / "development_predictions.npz", **archived)
    dump(HERE / "development.json", dict(selected=active, options=asdict(options), scores=scores,
         rounds=rounds, fingerprints=evidence, prediction_sha256=digest(HERE / "development_predictions.npz")))
    print([(r["round"], round(r["after"], 5), r["accepted"]) for r in rounds], active)


if __name__ == "__main__":
    develop()
