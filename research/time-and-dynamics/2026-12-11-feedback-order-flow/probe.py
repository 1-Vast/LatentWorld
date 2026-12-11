"""Remove the last actual event's feedback term without changing its cached past."""

import json
from pathlib import Path
import sys

import numpy as np

from verify import explicit


def run(source, out):
    out.mkdir(exist_ok=True, parents=True)
    details = {}
    for file in sorted(source.glob("irregular_*.npz")):
        results = {}
        with np.load(file, allow_pickle=False) as data:
            full = data["path_contractive_recursion_recursive"]
            for folder in sorted(k.removesuffix("score") for k in data.files if k.endswith("_score")):
                base, score, truth = (data[folder+k] for k in ("base", "score", "actual"))
                result = []
                for start, after in zip(base, score):
                    ablated = explicit(data["light"], data, data["contractive_recursive"],
                                       True, erase=start+1, full=True)
                    np.testing.assert_allclose(ablated[:start+2], full[:start+2], atol=1e-11, rtol=0)
                    result.append(ablated[after] - ablated[start])
                results[folder] = result[0] - result[1]
                expected = data[folder+"contractive_recursion_recursive"]
                details[file.stem+"/"+folder] = dict(
                    full_mse=float(np.mean((expected - truth)**2)),
                    removed_mse=float(np.mean((results[folder] - truth)**2)),
                    feedback_rms=float(np.sqrt(np.mean((expected - results[folder])**2))))
        np.savez_compressed(out / ("probe_" + file.name), **results)
    return details


if __name__ == "__main__":
    print(json.dumps(run(*(Path(x) for x in sys.argv[1:])), indent=2))
