"""Audit original per-donor results, script hashes, archives and coordinate contract."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tarfile

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
HISTORY = ROOT / "research/phase4_r2"
SOURCE = HISTORY / "results/continuation"
sys.path.insert(0, str(ROOT))
from src.world import LatentWorld, WorldConfig


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def run():
    replay = read(SOURCE / "parse_generator_replay/protocol.json")
    script = {name: digest(HISTORY / "scripts" / f"{name}.py")
              for name in ("parse_predictor", "parse_distribution", "parse_generator_replay")}
    assert script["parse_generator_replay"] == replay["script_sha256"]
    rmses, saved_rows, checkpoints = defaultdict(list), [], {}
    max_delta = 0.
    for seed in (7, 17, 29):
        name = f"seed_{seed}.json"
        original = read(SOURCE / "parse_predictor" / name)
        flow = read(SOURCE / "parse_distribution" / name)
        check = read(SOURCE / "parse_generator_replay" / name)
        assert digest(SOURCE / "parse_predictor" / name) == check["predictor_receipt_sha256"]
        assert digest(SOURCE / "parse_distribution" / name) == check["distribution_receipt_sha256"]
        assert script["parse_predictor"] == original["script_sha256"]
        assert script["parse_distribution"] == flow["script_sha256"]
        assert original["clouds_sha256"] == replay["clouds_sha256"] == flow["clouds_sha256"]
        assert original["checkpoint_sha256"] == flow["frozen_checkpoint_sha256"] == check["checkpoint_sha256"]
        checkpoints[seed] = check["checkpoint_sha256"]
        for fold, comparison, generator in zip(original["folds"], check["folds"], flow["folds"], strict=True):
            assert fold["weights_sha256"] == comparison["predictor_sha256"]
            assert generator["checkpoint_sha256"] == comparison["flow_sha256"]
            for row in fold["rows"]:
                rmses[row["arm"]].append(row["rmse"])
                saved_rows.append({"seed": seed, "fold": fold["fold"], **row})
                if row["arm"] == "structured":
                    max_delta = max(max_delta, abs(row["rmse"] - comparison["recovered_anchor_rmse"][row["donor"]]))
    assert all(len(rows) == 36 for rows in rmses.values())
    assert max_delta < 1e-5
    packages = {}
    for archive in sorted((HISTORY / "results").glob("*.tgz")):
        with tarfile.open(archive, "r:gz") as tar:
            names = tar.getnames()
            packages[archive.name] = [s for s in names if s.endswith("clouds.npz") or
                                      ("reactome_biological_anchor_" in s and s.endswith("best.pt"))]
    expected = [SOURCE / "parse_clouds/clouds.npz",
                *(SOURCE / f"reactome_biological_anchor_{seed}/best.pt" for seed in (7, 17, 29))]
    # Finite nonidentity fixture verifies which coordinate vector each entry expects.
    torch.set_num_threads(1)
    torch.manual_seed(56)
    model = LatentWorld(WorldConfig.small(16)).double().eval()
    with torch.no_grad():
        model.latent_std.copy_(torch.linspace(.4, 1.8, model.config.latent))
        model.latent_mean.copy_(torch.linspace(-1., 1., model.config.latent))
        counts = torch.randn(1, 11, 16, dtype=torch.float64)
        raw = model.encoder(counts, torch.ones_like(counts, dtype=torch.bool))[0]
        consistent = (model.decoder(raw) - model.decode(model.normalize(raw))).abs().max().item()
        repeated = (model.decoder(raw) - model.decode(raw)).abs().max().item()
    assert consistent < 1e-12 and repeated > .01
    output = dict(script_sha256=script, frozen_checkpoint_sha256=checkpoints,
                  historical_cloud_sha256=replay["clouds_sha256"],
                  original_rmse_mean={k: float(np.mean(v)) for k, v in rmses.items()},
                  rows=saved_rows, historical_replay_anchor_maxdiff=max_delta,
                  expected_local_files={p.relative_to(HISTORY).as_posix():p.is_file() for p in expected},
                  matching_local_evidence_pack_entries=packages,
                  current_nonidentity_fixture={"raw_vs_normalized_entry_maxdiff": consistent,
                                               "double_inverse_transform_maxdiff": repeated,
                                               "fixture_seed":56})
    (HERE / "decoder-audit.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(output["original_rmse_mean"], max_delta, consistent, repeated)


if __name__ == "__main__":
    run()
