"""Benchmark and fit the frozen compact representation using the native loss."""
import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import resource
import sys
import time

import numpy as np
import torch

from prepare import digest, save
from probe import load
from state_checks import verify
from src.world.config import WorldConfig
from src.world.model import LatentWorld
from src.world.objectives import representation_loss


COMPACT_MODEL = dict(groups=16, width=128, latent=32, heads=4, encoder_depth=4, context_depth=2,
                     flow_depth=2, decoder_depth=2, action_dim=64, slots=8, anchor_programs=True,
                     center_samples=True, spatial_effect=False)
SEED = 7
CORPUS = Path("/root/autodl-tmp/lcw_corpora_20261204")


def alloc_record():
    return dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)


def transfer(x, valid, observed):
    x = torch.as_tensor(x, dtype=torch.float32, device="cuda")
    valid = torch.as_tensor(valid, dtype=torch.bool, device="cuda")
    observed = torch.as_tensor(observed, dtype=torch.bool, device="cuda")
    return dict(x=x, valid=valid, observed=observed[:, None, :].expand_as(x))


def step(model, opt, batch):
    opt.zero_grad(set_to_none=True)
    loss, _ = representation_loss(model, batch, mask_rate=0.35, spatial_mode="off")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
    if not torch.isfinite(loss) or not torch.isfinite(norm):
        raise RuntimeError("invalid pretraining update")
    opt.step()
    return float(loss.detach())


def benchmark(args):
    params = verify("cuda")
    device = torch.cuda.get_device_properties(0)
    frozen, _, edges, clouds, masks = load(args.manifest, False)
    ids = list(dict.fromkeys(r["source_id"] for r in edges if r["role"] == "fit" and len(clouds[r["source_id"]]) == 64))[:16]
    assert len(ids) == 16
    arrays = np.stack([clouds[pid] for pid in ids]), np.ones((16, 64), dtype=bool), np.stack([masks[pid] for pid in ids])
    results = {}
    for size in (4, 8, 16):
        torch.cuda.reset_peak_memory_stats()
        model = LatentWorld(WorldConfig(2048, **COMPACT_MODEL)).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        times, waits = [], []
        for i in range(70):
            before = time.monotonic()
            view = transfer(*(array[:size] for array in arrays))
            torch.cuda.synchronize()
            ready = time.monotonic()
            step(model, opt, view)
            torch.cuda.synchronize()
            if i >= 20:
                times.append(time.monotonic() - before)
                waits.append(ready - before)
        results[str(size)] = dict(median_seconds=float(np.median(times)), p90_seconds=float(np.quantile(times, .9)),
                                  measured_steps=len(times), warmup_steps=20,
                                  median_input_seconds=float(np.median(waits)), fp32_finite=True, **alloc_record())
        del model, opt, view
        torch.cuda.empty_cache()
    bf16 = {"supported": torch.cuda.is_bf16_supported(), "selected_precision": "fp32"}
    if bf16["supported"]:
        model = LatentWorld(WorldConfig(2048, **COMPACT_MODEL)).cuda().eval()
        batch = transfer(*(array[:4] for array in arrays))
        with torch.no_grad():
            fp = model.encode(batch).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                low = model.encode(batch).float()
        bf16.update(finite=bool(torch.isfinite(low).all()), relative_l2=float((fp-low).norm()/fp.norm()))
    eligible = [int(key) for key, val in results.items()
                if val["peak_allocated_bytes"] <= 40e9 and val["peak_rss_bytes"] <= 75e9]
    assert eligible
    save(args.out / "throughput.json", dict(seed=SEED, device=device.name, memory_bytes=device.total_memory,
         torch=torch.__version__, cuda=torch.version.cuda, model=COMPACT_MODEL, batch=max(eligible),
         metrics=results, bf16=bf16, moment_checks=params, frozen_input_hash=digest(args.manifest)))


def static_inputs(args):
    folder = CORPUS / "large/static"
    sys.path.append(str(CORPUS/"scripts"))
    from indexed_training import open_archive
    archive = open_archive(folder)
    rng = np.random.default_rng(SEED)
    valid = archive.data["source_valid"]
    train = np.flatnonzero(archive.splits == "train")
    val = np.flatnonzero(archive.splits == "val")
    # Stratified bag sampling proportional to the observed bags in each study/donor/sample.
    strata = defaultdict(list)
    for i in train:
        keys = ("source_dataset_id", "source_donor_id", "source_sample_id")
        strata[tuple(archive.data[key][i] for key in keys)].append(i)
    ratio = 520000 / valid[train].sum()
    selected = set()
    for rows in strata.values():
        selected.update(rng.choice(rows, min(len(rows), max(1, round(len(rows)*ratio))), replace=False).tolist())
    selected = np.array(sorted(selected))
    assert 500000 <= int(valid[selected].sum()) <= 1000000
    held = rng.choice(val, 256, replace=False)
    config = dict(num_train_studies=len(set(archive.data["source_dataset_id"][selected])),
                  num_train_groups=len({tuple(archive.data[k][i] for k in ("source_dataset_id", "source_donor_id",
                         "source_sample_id")) for i in selected}),
                  train_cells=int(valid[selected].sum()), train_bags=len(selected), held_bags=len(held),
                  static_index_sha256=digest(folder/"index.json"), genes_sha256=digest(folder/"genes.tsv"), seed=SEED,
                  train_cells_by_study=dict(Counter({s: int(valid[selected[archive.data["source_dataset_id"][selected]==s]].sum())
                       for s in set(archive.data["source_dataset_id"][selected])})))
    np.savez_compressed(args.out/"static_selection.npz", train=selected, val=held)
    save(args.out/"static_selection.json", config)
    return archive, selected, held, rng


def train(args):
    start = time.monotonic()
    stop_after = 0.85 * int(os.environ["LW_ARM_SECONDS"])
    perf = json.loads((args.out/"throughput.json").read_text())
    size = perf["batch"]
    archive, chosen, held, rand = static_inputs(args)
    valid = archive.data["source_valid"]
    expr = archive.data["source_x"]
    masks = archive.data["source_observed"]
    arch = WorldConfig(2048, **COMPACT_MODEL)
    model = LatentWorld(arch).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    held_x = expr[held]
    held_clouds = [transfer(held_x[i:i+size], valid[held[i:i+size]], masks[held[i:i+size]])
                   for i in range(0, len(held), size)]
    # Load each H5AD in original row order over modest CPU blocks, then shuffle inside the block.
    # All admitted bags remain sampled without replacement within each epoch.
    order = rand.permutation(chosen)
    best = np.inf
    current_step = train_bags = train_cells = 0
    used = set()

    @torch.no_grad()
    def evaluate():
        model.eval()
        squares = count = 0
        for view in held_clouds:
            mask = view["valid"][..., None] & view["observed"]
            estimate = model.decoder(model.encode(view))
            squares += float((estimate[mask] - view["x"][mask]).square().sum())
            count += int(mask.sum())
        model.train()
        return squares / count

    def checkpoint(name, log, val_loss):
        model_path = args.out/name
        tmp = model_path.with_suffix(".tmp")
        torch.save(dict(state=model.state_dict(), optimizer=optimizer.state_dict(), config=arch.to_dict(),
                        rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(), numpy_rng=rand.bit_generator.state,
                        steps=current_step, epochs_finished=epoch, block_start=start_ix, training_bags=train_bags,
                        selection_sha256=digest(args.out/"static_selection.npz"), static_dev_mse=val_loss), tmp)
        tmp.replace(model_path)
        log.writerow([current_step, train_bags, train_cells, val_loss, time.monotonic()-start, name])

    max_steps = int(stop_after / perf["metrics"][str(size)]["p90_seconds"])
    with (args.out/"train_metrics.csv").open("w", newline="") as f:
        log = csv.writer(f)
        log.writerow(["steps", "train_bags", "train_cells", "static_dev_mse", "wall_seconds", "checkpoint"])
        epoch = 0
        while current_step < max_steps and time.monotonic()-start < stop_after:
            for start_ix in range(0, len(order), 256):
                if current_step >= max_steps or time.monotonic()-start >= stop_after:
                    break
                idx = order[start_ix:start_ix+256]
                x = expr[idx]
                m = masks[idx]
                for j in range(0, len(idx), size):
                    rows = idx[j:j+size]
                    step(model, optimizer, transfer(x[j:j+size], valid[rows], m[j:j+size]))
                    train_bags += len(rows)
                    train_cells += int(valid[rows].sum())
                    used.update(map(int, rows))
                    current_step += 1
                    if current_step == 1 or current_step % 1000 == 0:
                        val_loss = evaluate()
                        if val_loss < best:
                            best = val_loss
                            checkpoint("representation-best.pt", log, val_loss)
                        f.flush()
                        print(f"step {current_step}, static dev loss {val_loss:.6g}", flush=True)
                    if current_step >= max_steps or time.monotonic()-start >= stop_after:
                        break
            if current_step >= max_steps or time.monotonic()-start >= stop_after:
                break
            epoch += 1
            order = rand.permutation(chosen)
        assert current_step > 0
        val_loss = evaluate()
        if val_loss < best:
            checkpoint("representation-best.pt", log, val_loss)
            best = val_loss
        checkpoint("representation-last.pt", log, val_loss)
    save(args.out/"training_receipt.json", dict(batch=size, precision="float32", max_steps=max_steps, steps=current_step,
         train_bags=train_bags, train_cell_draws=train_cells, unique_bags=len(used), unique_cells=int(valid[list(used)].sum()),
         completed_epochs=epoch, best_static_dev_mse=best, wall_seconds=time.monotonic()-start, **alloc_record(),
         weights_sha256=digest(args.out/"representation-best.pt")))


def encode(args):
    _, _, edges, clouds, masks = load(args.manifest, args.historical)
    ckpt = args.out/"representation-best.pt"
    model_path = torch.load(ckpt, map_location="cpu", weights_only=False)
    arch = WorldConfig(**model_path["config"])
    model = LatentWorld(arch)
    model.load_state_dict(model_path["state"])
    model = model.to(args.device).eval()
    pids = sorted(clouds)
    encoded = np.zeros((len(pids), 64, arch.latent), dtype="f4")
    with torch.no_grad():
        for i in range(0, len(pids), 16):
            ids = pids[i:i+16]
            x = np.zeros((len(ids), 64, 2048), dtype="f4")
            valid = np.zeros((len(ids), 64), dtype=bool)
            for j, pid in enumerate(ids):
                n = len(clouds[pid])
                x[j,:n] = clouds[pid]
                valid[j,:n] = True
            tx = torch.as_tensor(x, device=args.device)
            mask = torch.as_tensor(np.stack([masks[pid] for pid in ids]), device=args.device)
            encoded[i:i+len(ids)] = model.encode(dict(x=tx, valid=torch.as_tensor(valid, device=args.device),
                observed=mask[:, None].expand_as(tx))).cpu().numpy()
    path = args.out/("embeddings-historical.npz" if args.historical else "embeddings-development.npz")
    np.savez_compressed(path, x=encoded, population_ids=pids, manifest_hash=digest(args.manifest),
                        checkpoint_hash=digest(ckpt))
    save(path.with_suffix(".json"), dict(cache_sha256=digest(path), encoder_sha256=digest(ckpt),
         partition_sha256=digest(args.manifest), feature_sha256=json.loads(args.manifest.read_text())["feature_order_sha256"],
         normalization="raw full-library CP10K, log1p before export and native masked encoder",
         normalization_sha256=__import__("hashlib").sha256(json.dumps(json.loads(args.manifest.read_text())["normalization"],
             sort_keys=True).encode()).hexdigest(),
         sampling_seed=SEED, rows=len(pids), include_historical=args.historical))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["benchmark", "train", "encode"])
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--historical", action="store_true")
    a = p.parse_args()
    torch.manual_seed(SEED)
    torch.set_num_threads(3)
    a.out.mkdir(parents=True, exist_ok=True)
    {"benchmark":benchmark, "train":train, "encode":encode}[a.mode](a)
