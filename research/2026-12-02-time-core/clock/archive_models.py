"""Save and replay the ten development proposals with the same held-out inputs."""
import json
from pathlib import Path
import sys

from run import Factor, HERE, Spec, dataset, predict
import numpy as np

sys.path.insert(0, str(HERE.parents[2]))
from src.world.physical_time import PhysicalTimeTransition


def main():
    output = HERE / "weights"
    output.mkdir(exist_ok=True)
    records = json.loads((HERE / "development.json").read_text())["rounds"]
    errors = {}
    with np.load(HERE / "predictions.npz") as predictions:
        for name in ("Cuomo", "Jerber"):
            train, groups, x, _, times, genes = dataset(name, "test")
            for row in records:
                model = Factor(train, times, groups, Spec(**row["candidate"]))
                fields = ("t", "mean", "loading", "scale", "half_life", "penalty")
                path = output / f"{name}-r{row['round']:02d}.npz"
                np.savez_compressed(path, **{k: getattr(model, k) for k in fields},
                                    feature_names=genes, condition=name, time_unit="hours")
                with np.load(path) as saved:
                    frozen = Factor.__new__(Factor)
                    for key in fields:
                        setattr(frozen, key, saved[key])
                replay = predict(x, times, lambda q, i, j:
                                 frozen.path(q, times[i], np.diff(times[i:j+1]))[:, -1])
                errors[path.name] = float(abs(replay - predictions[f"{name}_r{row['round']}"]).max())
            path = output / f"{name}.pt"
            public = PhysicalTimeTransition.fit(train, times, feature_names=genes, condition_id=name,
                                                group_ids=groups)
            public.save(path)
            import torch
            frozen = PhysicalTimeTransition.from_checkpoint(torch.load(path, map_location="cpu", weights_only=True))
            def forecast(q, i, j):
                origin = frozen.initial_state(q, feature_names=genes, condition_id=name, start_hours=times[i])
                return frozen.rollout(origin, np.diff(times[i:j+1]))[0][:, -1]
            errors[path.name] = float(abs(predict(x, times, forecast) - predictions[name+"_chosen"]).max())
    assert len(errors) == 22 and max(errors.values()) < 1e-8
    (HERE / "weight-replay.json").write_text(json.dumps(errors, indent=2) + "\n")


if __name__ == "__main__":
    main()
