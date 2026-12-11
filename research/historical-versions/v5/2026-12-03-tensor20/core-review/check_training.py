"""Compare the published CLI with the isolated training prototype on real Jerber paths."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SCALING = HERE.parent / "scaling"
DATA = ROOT / "research/2026-12-02-core-integration/production"


def main():
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "PYTHONDONTWRITEBYTECODE": "1"}
    files = sorted([ROOT / "main.py", *(ROOT / "src").rglob("*.py")])
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode() + bytes(1) + path.read_bytes())
    common = ["--data", str(DATA / "inputs/edges.npz"), "--parent",
              str(DATA / "artifacts/representation.pt"), "--batch", "8", "--steps", "4",
              "--eval-every", "2", "--accumulation-steps", "2", "--seed", "54", "--device", "cpu"]
    report = dict(core_sha256=digest.hexdigest(), source_files=len(files), torch=str(torch.__version__),
                  cli=common[4:], checkpoint_comparisons={})
    with tempfile.TemporaryDirectory() as temporary:
        temp = Path(temporary)
        overlay = temp / "core"
        subprocess.run([sys.executable, "-B", str(SCALING / "overlay.py"), str(ROOT), str(overlay)],
                       check=True, env=env)
        patch = HERE / "fastpath-fixes.patch"
        subprocess.run(["git", "apply", "--check", str(patch)], cwd=overlay, check=True)
        subprocess.run(["git", "apply", str(patch)], cwd=overlay, check=True)
        report["patch_sha256"] = hashlib.sha256(patch.read_bytes()).hexdigest()
        for mode in ("production", "group", "cache"):
            entry = (ROOT if mode == "production" else overlay) / "main.py"
            options = [] if mode == "production" else ["--path-batching", mode]
            output = temp / f"{mode}.pt"
            result = subprocess.run([sys.executable, "-B", str(entry), "fit-transition", *common,
                                     "--out", str(output), *options], env=env, capture_output=True, text=True)
            if result.returncode:
                raise RuntimeError(result.stderr)
            payload = torch.load(output, map_location="cpu", weights_only=True)
            history = payload["history"]
            weights = payload["world_state"]
            if mode == "production":
                ref = weights
                ref_history = history
            assert weights.keys() == ref.keys()
            errors = {k: (v.double() - ref[k].double()).abs().max().item()
                      for k, v in weights.items() if v.numel()}
            max_weight = max(errors.values())
            max_validation = max(abs(a["validation"] - b["validation"])
                                 for a,b in zip(history,ref_history,strict=True))
            assert max_weight < 1e-5 and max_validation < 1e-5
            report["checkpoint_comparisons"][mode] = dict(history=history, max_weight_diff=max_weight,
                                                          max_validation_diff=max_validation,
                                                          compared_tensors=len(errors))
    (HERE / "training.json").write_text(json.dumps(report,allow_nan=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report["checkpoint_comparisons"]))


if __name__ == "__main__":
    main()
