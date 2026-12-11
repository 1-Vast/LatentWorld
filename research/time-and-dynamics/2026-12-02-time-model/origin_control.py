"""Keep the schedule fixed; substitute every other eligible starting population in turn."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    result = {}
    for name in ("cuomo", "jerber"):
        with np.load(ROOT / f"{name}_pred.npz") as data:
            groups = data["group"]
            hops = np.diff(data["pairs"], axis=1).ravel()
            truth = data["truth"]
            panel = {}
            for arm in ("chosen", "direct_ridge", "stage_mean"):
                pred = data[arm]
                # Errors[original target, replacement origin, path].
                errors = np.sqrt(((truth[:, None] - pred[None, :]) ** 2).mean(axis=-1))
                rows = []
                for i, group in enumerate(groups):
                    eligible = np.arange(len(groups)) != i
                    if name == "cuomo":
                        eligible &= groups == group
                    assert np.any(eligible)
                    rows.append(errors[i, eligible].mean(axis=0))
                wrong = np.stack(rows)
                own = errors[np.arange(len(groups)), np.arange(len(groups))]
                def reduce(values, mask):
                    return np.mean([values[mask][:, hops == lag].mean() for lag in np.unique(hops)])
                panel[arm] = {}
                for label, values in (("own", own), ("exchanged", wrong)):
                    by_group = {str(g): float(reduce(values, g == groups)) for g in np.unique(groups)}
                    panel[arm][label] = {"macro": float(np.mean(list(by_group.values()))), "by_group": by_group}
                if arm == "stage_mean":
                    assert abs(panel[arm]["own"]["macro"] - panel[arm]["exchanged"]["macro"]) < 1e-12
            result[name] = panel
    (ROOT / "origin_control.json").write_text(json.dumps(result, indent=2))
    for name, panel in result.items():
        print(name, {a: [x["own"]["macro"], x["exchanged"]["macro"]] for a, x in panel.items()})


if __name__ == "__main__":
    main()
