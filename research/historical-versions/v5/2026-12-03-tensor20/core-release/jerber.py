"""Exercise the released CLI on archived, measured Jerber trajectories."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[3]
PANEL = PROJECT / "research/2026-12-02-core-integration/production"


def run(core, output, reference_core):
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    data = PANEL / "inputs/edges.npz"
    parent = PANEL / "artifacts/representation.pt"
    results = {"dataset_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
               "representation_sha256": hashlib.sha256(parent.read_bytes()).hexdigest(),
               "device": "cpu", "torch": str(torch.__version__), "modes": {}}

    def cli(*args, checkout=core):
        subprocess.run([sys.executable, "-B", str(checkout / "main.py"), *map(str,args)],
                       cwd=checkout, env=env, check=True, stdout=subprocess.DEVNULL)

    with tempfile.TemporaryDirectory() as folder:
        modes = ["serial", "default", "cache"]
        if reference_core:
            modes.insert(0, "previous_main")
        for mode in modes:
            checkpoint = Path(folder) / (mode + ".pt")
            switch = [] if mode in ("default","previous_main") else ["--path-batching", mode]
            cli("fit-transition", "--data", data, "--parent", parent, "--batch", 8,
                "--steps", 4, "--eval-every", 2, "--accumulation-steps", 2, "--seed", 54,
                "--device", "cpu", "--out", checkpoint, *switch,
                checkout=reference_core if mode == "previous_main" else core)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            weights = payload["world_state"]
            validation = [row["validation"] for row in payload["history"]]
            if mode == modes[0]:
                reference_weights, reference_validation = weights, validation
            assert reference_weights.keys() == weights.keys()
            error = max((weights[k].double()-reference_weights[k].double()).abs().max().item()
                        for k in weights if weights[k].numel())
            validation_error = max(abs(x-y) for x,y in zip(validation,reference_validation,strict=True))
            assert error < 1e-5 and validation_error < 1e-5
            results["modes"][mode] = dict(weight_max_diff=error, validation=validation,
                                          validation_max_diff=validation_error, tensors=len(weights))
        scores = Path(folder) / "scores.json"
        cli("evaluate-rollout", "--data", data, "--checkpoint", PANEL/"artifacts/base.pt",
            "--out", scores, "--cap", 16, "--seed", 23)
        held = json.loads(scores.read_text(encoding="utf-8"))
        end = held["horizons"]["2"]
        assert end["scores"]["open"]["groups"] == 7 and end["branches"]["pairs"] == 0
        skip = end["scores"]["skip_first_specific"]
        matched = end["scores"]["skip_first_matched_open"]
        assert skip["paths"] == matched["paths"] == skip["groups"] == 7
        assert abs(matched["group_macro_rmse"]-end["scores"]["open"]["group_macro_rmse"]) < 1e-12
        results["held_two_steps"] = end["scores"]
        results["action_branch_pairs"] = end["branches"]["pairs"]
    output.write_text(json.dumps(results, allow_nan=False, indent=2)+"\n",encoding="utf-8")
    print(json.dumps(results, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--core", type=Path, default=PROJECT)
    parser.add_argument("--reference-core", type=Path, help="previous main checkout used for parity testing")
    parser.add_argument("--out", type=Path, default=HERE/"jerber.json")
    args = parser.parse_args()
    run(args.core.resolve(), args.out, args.reference_core.resolve() if args.reference_core else None)
