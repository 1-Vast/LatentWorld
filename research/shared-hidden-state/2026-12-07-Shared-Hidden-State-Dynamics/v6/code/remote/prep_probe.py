"""v6 readiness probe: emit one JSON receipt describing host, interpreter and frozen assets.

Read-only. Writes nothing except the JSON it prints to stdout. Nothing here is a
scientific measurement: every field is either an environment fact or a file identity
(size / mtime / sha256) for an asset a v6 experiment would consume.

Usage (on the host, with the project interpreter):
  /root/autodl-tmp/latentcellworld_validation_20261130/mirror/venv/bin/python \
      prep_probe.py > prep_env.json
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

# Files whose *identity* matters for v6. `hash` False = record size/mtime only,
# used for the multi-GB arrays where a full read costs more than the receipt is worth.
ASSETS = [
    # frozen D2 natural split and its source corpora
    ("d2_split_manifest", "/root/autodl-tmp/lw_protocol_20261207/evidence/split_manifest.json", True),
    ("d2_edges", "/root/autodl-tmp/lcw_corpora_20261204/large/temporal/edges.npz", True),
    ("d2_cell_manifest", "/root/autodl-tmp/lcw_corpora_20261204/large/temporal/cell_manifest.tsv.gz", True),
    ("d2_corpora_receipt", "/root/autodl-tmp/lcw_corpora_20261204/large/temporal/receipt.json", True),
    # D0 static corpus built in v5 e04
    ("d0_expression", "/root/autodl-tmp/lw_state_007/20261208/e04/data/expression.npy", False),
    ("d0_axis", "/root/autodl-tmp/lw_state_007/20261208/e04/data/axis.tsv", True),
    ("d0_metadata", "/root/autodl-tmp/lw_state_007/20261208/e04/data/metadata.npz", False),
    ("d0_manifest", "/root/autodl-tmp/lw_state_007/20261208/e04/data/manifest.json", True),
    ("d0_checkpoint_5k", "/root/autodl-tmp/lw_state_007/20261208/e04/results/a2-full-s19/step-5000.pt", True),
    # D1 sci-Plex3 matched-mask corpus used by the response arms
    ("d1_sci_wells", "/root/autodl-tmp/lcw_drug_scaffold.JHPyYVsE/sci-wells-2048.npz", False),
]

# v5 code that v6 would either reuse or deliberately replace. Hashes pin the version
# that produced v5's numbers; a mismatch later means the comparison changed.
CODE_DIRS = [
    "/root/autodl-tmp/lw_protocol_20261207/code",
    "/root/autodl-tmp/lw_state_002/code",
    "/root/autodl-tmp/lw_state_007/20261208/natural",
    "/root/autodl-tmp/lw_state_007/20261208/e04/code",
]

PACKAGES = ["numpy", "scipy", "torch", "anndata", "h5py", "pandas", "sklearn", "scanpy", "ot"]


def sha256_of(path: Path, chunk: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def file_receipt(path: Path, do_hash: bool) -> dict:
    if not path.exists():
        return {"path": str(path), "state": "missing"}
    stat = path.stat()
    out = {
        "path": str(path),
        "state": "present",
        "bytes": stat.st_size,
        "mtime_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(stat.st_mtime)),
    }
    if do_hash:
        out["sha256"] = sha256_of(path)
    return out


def dir_receipt(path: Path) -> dict:
    if not path.is_dir():
        return {"path": str(path), "state": "missing"}
    files = sorted(p for p in path.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
    rows = [{"name": str(p.relative_to(path)), "bytes": p.stat().st_size, "sha256": sha256_of(p)}
            for p in files]
    joined = hashlib.sha256(
        "".join(f"{r['name']}  {r['sha256']}\n" for r in rows).encode()
    ).hexdigest()
    return {"path": str(path), "state": "present", "n_files": len(rows), "tree_sha256": joined,
            "files": rows}


def package_receipt() -> dict:
    out = {}
    for name in PACKAGES:
        try:
            module = __import__(name)
            out[name] = getattr(module, "__version__", "no __version__")
        except Exception as error:  # noqa: BLE001 - a missing package is a fact, not an error
            out[name] = f"MISSING ({type(error).__name__})"
    return out


def gpu_receipt() -> dict:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"cuda_available": False}
        free, total = torch.cuda.mem_get_info()
        # a real allocation, not just availability: the previous rounds' failures were
        # sometimes "cuda True" on a host that could not allocate.
        probe = torch.randn(1024, device="cuda")
        value = float((probe * probe).sum())
        torch.cuda.synchronize()
        return {
            "cuda_available": True,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "device_name": torch.cuda.get_device_name(0),
            "total_mib": total // 2**20,
            "free_mib": free // 2**20,
            "alloc_probe_sum": value,
            "cudnn": torch.backends.cudnn.version(),
        }
    except Exception as error:  # noqa: BLE001
        return {"cuda_available": False, "error": f"{type(error).__name__}: {error}"}


def nvidia_smi() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=30, check=False,
        ).stdout.strip()
    except Exception as error:  # noqa: BLE001
        return f"unavailable: {type(error).__name__}"


def disk_receipt() -> dict:
    out = {}
    for mount in ("/", "/root/autodl-tmp"):
        try:
            usage = shutil.disk_usage(mount)
            out[mount] = {"total_gib": round(usage.total / 2**30, 1),
                          "free_gib": round(usage.free / 2**30, 1)}
        except OSError as error:
            out[mount] = {"error": str(error)}
    return out


def main() -> None:
    receipt = {
        "schema": 1,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "kernel": platform.release(),
            "cpu_count": os.cpu_count(),
            "loadavg": list(os.getloadavg()),
            "mem_total_gib": round(
                int(next(line.split()[1] for line in open("/proc/meminfo"))) / 2**20, 1
            ),
        },
        "interpreter": {"executable": sys.executable, "version": sys.version.split()[0]},
        "packages": package_receipt(),
        "gpu": gpu_receipt(),
        "nvidia_smi": nvidia_smi(),
        "disk": disk_receipt(),
        "assets": [dict(name=name, **file_receipt(Path(path), do_hash))
                   for name, path, do_hash in ASSETS],
        "code_trees": [dir_receipt(Path(path)) for path in CODE_DIRS],
    }
    json.dump(receipt, sys.stdout, indent=2, sort_keys=False)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
