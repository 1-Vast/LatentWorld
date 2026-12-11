"""Replay the six archived synthetic experiments using the current core."""
import json

import numpy as np

from run import HERE, controlled


def main():
    archived = json.loads((HERE / "result.json").read_text(encoding="utf-8"))["controlled"]
    results = {seed: controlled(int(seed)) for seed in archived}
    for seed, measures in results.items():
        for metric, value in measures.items():
            np.testing.assert_allclose(value, archived[seed][metric], rtol=1e-8, atol=1e-12,
                                       err_msg=f"seed={seed}, metric={metric}")
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
