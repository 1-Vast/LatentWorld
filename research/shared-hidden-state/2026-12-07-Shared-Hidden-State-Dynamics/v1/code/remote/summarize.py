"""Record historical seed variation, identity-aware effects, and artifact hashes."""
import csv
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from prepare import digest, save


def read(path):
    return json.loads(path.read_text())


evidence = Path("evidence")
frozen = read(evidence / "frozen_config.json")
representation, arm = frozen["selected_representation"], frozen["selected_arm"]
dev = read(evidence / "development-final/scores.json")
assert dev["status"] == frozen["h1"] == "FAIL"
manifest = read(evidence / "split_manifest.json")
assert digest(evidence / "split_manifest.json") == frozen["split_sha256"]
assert all(not p for p in (manifest["independent_confirmation"], frozen["independent_confirmation"]))
components = {r["group_id"]: r["component"] for r in manifest["edges"]}
assert all(r["component"] == components[r["group_id"]] for r in manifest["edges"])
seeds = frozen["historical_seeds"]
scores, draws, checks = [], defaultdict(list), []
for seed in seeds:
    folder = evidence / f"historical-{seed}"
    scored = read(folder / "scores.json")
    assert scored["chosen_by_representation"][representation] == arm
    assert scored["heldout_label_poison_checks"] > 0
    verified = read(folder / "verify.json")
    assert verified["status"] == "PASS"
    checks.append(verified["maximum_absolute_delta_rmse_difference"])
    metrics = scored["results"][representation]["historical_dev"]["metrics"]
    scores.append(dict(seed=seed, own=metrics[arm]["delta_rmse"], common=metrics["T1"]["delta_rmse"],
                       specific_r2=metrics[arm]["specific_r2"], swap_mse_gap=metrics[arm]["own_minus_swap_mse"]))
    for cohort, result in verified["study_level"][representation]["historical_dev"].items():
        for group, values in result["groups"].items():
            draws[(cohort, group)].append({k: v*v for k,v in values.items()})

by_study = {}
for (cohort, group), trials in draws.items():
    assert len(trials) == len(seeds)
    by_study.setdefault(cohort, {})[group] = {key: float(np.mean([t[key] for t in trials])) for key in trials[0]}
for study, groups in list(by_study.items()):
    ids = sorted(groups)
    def compare(sample):
        own = np.mean([groups[g]["own_delta_rmse"] for g in sample])
        common = np.mean([groups[g]["common_delta_rmse"] for g in sample])
        return float(1 - np.sqrt(own / common))
    clusters = [[g for g in ids if components[g] == c] for c in sorted({components[g] for g in ids})]
    rng = np.random.default_rng(34)
    boot = [compare([g for i in draws for g in clusters[i]])
            for draws in rng.integers(len(clusters), size=(2000, len(clusters)))]
    by_study[study] = dict(paired_improvement=compare(ids), cultures=len(ids), identity_components=len(clusters),
                          ci95=np.quantile(boot, [.025, .975]).tolist() if len(clusters)>1 else None,
                          per_culture={g:{k: float(np.sqrt(v)) for k,v in m.items()} for g,m in groups.items()},
                          leave_one_culture_out={g: compare([h for h in ids if h != g]) for g in ids} if len(ids)>1 else {})

ledger = list(csv.DictReader((evidence/"budget_ledger.csv").open()))
assert all(row["status"] == "PASS" for row in ledger)
gpu = sum(float(row["gpu_s"]) for row in ledger)
assert gpu <= 43200
upstream = dict(commit=subprocess.check_output(["git", "-C", "upstream", "rev-parse", "HEAD"], text=True).strip(),
                status=subprocess.check_output(["git", "-C", "upstream", "status", "--porcelain"], text=True).strip())
assert not upstream["status"]
throughput = read(evidence/"representation/throughput.json")
save(evidence/"environment.json", dict(cpu_platform=platform.platform(), python=platform.python_version(),
     torch=throughput["torch"], torch_cuda=throughput["cuda"], gpu=throughput["device"],
     vram_bytes=throughput["memory_bytes"], memory_limit_bytes=int(Path("/sys/fs/cgroup/memory.max").read_text()),
     driver=subprocess.check_output(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],text=True).strip(),
     upstream=upstream, dependencies_sha256=digest(evidence/"requirements.lock")))
save(evidence/"decisions.json", dict(
     H1=dict(status="FAIL", development=frozen["exact_gate"]),
     H2=dict(status="INCONCLUSIVE", reason="H1 gate failed. Moment and history probes were diagnostic."),
     H3=dict(status="NOT_TESTED", reason="Complex shared and stage-specific arms stopped at H1."),
     H4=dict(status="NOT_TESTED", reason="No admitted learned observation-update comparison."),
     H5=dict(status="NOT_TESTED", reason="No fixed-transition Flow experiment admitted."),
     H6=dict(status="NOT_TESTED", reason="No qualified parent and independent multi-stage data for the planned transfer."),
     E6=dict(status="HISTORICAL_REPLAY", independent_groups=0, seeds=seeds),
     gpu_seconds=gpu, remaining_gpu_seconds=43200-gpu, budget_transfers=[]))
save(evidence/"summary.json", dict(development=dev["results"][representation]["development"],
     representation=representation, probe=arm, historical=scores, by_study=by_study,
     historical_mean=float(np.mean([r["own"] for r in scores])),
     historical_seed_sd=float(np.std([r["own"] for r in scores], ddof=1)),
     reference_mean=float(np.mean([r["common"] for r in scores])),
     score_check_max_absolute_difference=max(checks), gpu_seconds=gpu))

retained = [*Path("code").glob("*"), *Path("logs").glob("*.log"), evidence/"split_manifest.json",
            *(evidence/name for name in ("environment.json","summary.json","data_audit.json","budget_ledger.csv",
               "frozen_config.json","synthetic_verification.json","sampling.json","decisions.json","r2_audit.txt"))]
for name in ("development-final", *(f"historical-{seed}" for seed in seeds), "native-baseline",
             "rollout-development", "rollout-historical", "representation"):
    retained.extend((evidence/name).glob("*"))
save(evidence/"artifacts.json", dict(recorded_utc=datetime.now(timezone.utc).isoformat(),
     files={str(p): dict(bytes=p.stat().st_size, sha256=digest(p)) for p in sorted(set(retained)) if p.is_file()}))
