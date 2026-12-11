"""E01: frozen shape intervention.  Same predicted mean, different state shape.

For every strict two-leg window (source -> mid -> end) we build the mid-state, run
ONE more step with the frozen native transition, decode, and compare against the
true end population mean.  Every arm shares the same predicted mean; only the
shape (support points / dispersion) differs.

Arms
  C0  native node_mean (the tensor that is actually recursed)
  C1  anchor + native flow residual          (flow conditioned on source memory)
  C2  anchor + future-state-only flow residual
  C3  anchor + residual resampled from a training window
  C4  anchor + Gaussian with training-calibrated diagonal scale
  C5  anchor x64 (degenerate: no shape)
  C6  observed mid support points            (OBSERVED reference, not open-loop)
  C7  anchor + centred observed mid shape    (SHAPE ORACLE)
  C8  observed mid mean + C1 shape           (MEAN ORACLE)
  C9  anchor + margin-matched wrong shape    (matched negative control)

Everything stays in the calibrated latent space; no decode->encode round trip.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import pad

DIGEST = "334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17"


def memory_from_state(anchor, world):
    tokens = pad(anchor, (0, world.config.width - world.config.latent))
    return tokens[:, None].expand(-1, world.config.slots + 1, -1).contiguous()


def centered(residual, n):
    residual = residual - residual.mean(1, keepdim=True)
    return residual * math.sqrt(n / (n - 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", type=Path, required=True)
    ap.add_argument("--match-code", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--points", type=int, default=64)
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N held-out rows")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    sys.path[:0] = [str(args.prior / "code"), str(args.match_code)]
    import probe
    from matched_rollout import strict_rows
    from src.world.blocks import masked_mean
    from src.world.data import Archive
    from src.world.trajectory import load_stepper

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    device = torch.device("cuda")
    rng = np.random.default_rng(args.seed)

    evidence = args.prior / "evidence"
    frozen = json.loads((evidence / "split_manifest.json").read_text())
    assert probe.digest(evidence / "split_manifest.json") == DIGEST
    source = Path(frozen["source"]) / "edges.npz"
    assert probe.digest(source) == frozen["checksums"]["edges.npz"]
    checkpoint = evidence / "native-baseline/transition.pt"
    model, _, stats = load_stepper(checkpoint, device)
    world = model.world.eval()
    world.requires_grad_(False)
    archive = Archive(source, "endpoint")

    # flows: prefer the re-trained pair, fall back to the world's own flow
    flows_path = args.prior / ".." / "20261208" / "flow" / "main" / "flows.pt"
    if not flows_path.exists():
        flows_path = Path("/root/autodl-tmp/lw_state_007/20261208/flow/main/flows.pt")
    sticks = torch.load(flows_path, map_location=device, weights_only=False)
    native = copy.deepcopy(world.flow).requires_grad_(False)
    state_only = copy.deepcopy(world.flow).requires_grad_(False)
    native.load_state_dict(sticks["native"])
    state_only.load_state_dict(sticks["state_only"])
    flow_sha = sha256(flows_path.read_bytes()).hexdigest()

    lookup = {r["edge_index"]: r for r in frozen["edges"]}
    prev = {(r["role"], r["trajectory_id"], r["target_id"]): r for r in lookup.values()}
    with np.load(evidence / "development-final/predictions.npz") as dev, \
         np.load(evidence / "historical-7/predictions.npz") as hist:
        take = strict_rows(dev, hist)
        rows = [lookup[int(hist["edge"][i])] for i in take]
    first = [prev[r["role"], r["trajectory_id"], r["source_id"]] for r in rows]
    fit = np.array([r["role"] == "fit" for r in rows])
    hold = ~fit
    if args.limit:
        idx = np.flatnonzero(hold)[:args.limit]
    else:
        idx = np.flatnonzero(hold)
    print(f"rows={len(rows)} fit={fit.sum()} held-out evaluated={len(idx)}")

    @torch.no_grad()
    def batch(ix):
        obs = archive.batch(ix, stats, device)
        cond = obs["condition"]
        return obs, model.action(cond), model.reference(cond)

    # ---- training-side residual pool (used by C3/C4/C9) -------------------
    fit_ix = [r["edge_index"] for r, f in zip(rows, fit) if f]
    pool = []
    for k in range(0, len(fit_ix), 8):
        obs, a, r = batch(fit_ix[k:k + 8])
        ty = world.normalize(world.encode(obs["target"]))
        res = ty - masked_mean(ty, obs["target"]["valid"])[:, None]
        pool.append(res[obs["target"]["valid"]].cpu())
    pool = torch.cat(pool, 0)
    pool_scale = pool.std(0)
    print(f"residual pool {tuple(pool.shape)}")

    results = {name: {"abs": [], "disp": [], "var": [], "cov": []}
               for name in ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]}
    mean_match = {name: [] for name in results}
    n = args.points

    for count, i in enumerate(idx):
        obs1, a1, r1 = batch([first[i]["edge_index"]])
        obs2, a2, r2 = batch([rows[i]["edge_index"]])
        info1, mem1 = world._condition(obs1["source"], a1, r1, "pretreatment")
        anchor1, z_native = info1["mean"], info1["node_mean"]
        valid1 = obs1["source"]["valid"]
        src = obs1["source"]

        z_mid = world.normalize(world.encode(obs2["source"]))
        v_mid = obs2["source"]["valid"]
        mid_mean = masked_mean(z_mid, v_mid)

        noise = torch.randn(1, n, world.config.latent, device=device)
        r_native = centered(native.sample(mem1, n, steps=8, noise=noise), n)
        r_state = centered(state_only.sample(memory_from_state(anchor1, world), n, steps=8, noise=noise), n)
        pick = pool[torch.randint(0, pool.shape[0], (1, n), device=pool.device)].to(device)
        r_gauss = torch.randn(1, n, world.config.latent, device=device) * pool_scale.to(device)
        # C9: one whole training window's shape, margin-matched by centring
        start = int(torch.randint(0, pool.shape[0] - n, (1,)).item())
        wrong = pool[start:start + n].unsqueeze(0).to(device)
        wrong = wrong - wrong.mean(1, keepdim=True)

        ones = torch.ones(1, n, dtype=torch.bool, device=device)
        arms = {
            "C0": (z_native, valid1),
            "C1": (anchor1[:, None] + r_native, ones),
            "C2": (anchor1[:, None] + r_state, ones),
            "C3": (anchor1[:, None] + pick, ones),
            "C4": (anchor1[:, None] + r_gauss, ones),
            "C5": (anchor1[:, None].expand(1, n, -1), ones),
            "C6": (z_mid, v_mid),
            "C7": (anchor1[:, None] + (z_mid - mid_mean[:, None]), v_mid),
            "C8": (mid_mean[:, None] + r_native, ones),
            "C9": (anchor1[:, None] + wrong, ones),
        }

        y_mid_ref = masked_mean(world.normalize(world.encode(obs1["target"])), obs1["target"]["valid"])
        y_end = masked_mean(world.normalize(world.encode(obs2["target"])), obs2["target"]["valid"])
        d_true = y_end - y_mid_ref

        for name, (z_arm, v_arm) in arms.items():
            state = {**src, "z": z_arm, "valid": v_arm}
            out = world.step(state, a2, r2,
                             elapsed_hours=obs2["source"]["elapsed_hours"],
                             event=obs2["source"]["event"], source_kind="pretreatment")
            z2, v2 = out["z"], out["valid"]
            pred_end = masked_mean(z2, v2)
            pred_mid = masked_mean(z_arm, v_arm)
            results[name]["abs"].append(float(((pred_end - y_end) ** 2).mean()))
            # shape-sensitive: decoded RNA dispersion vs the real target dispersion
            rna = world.decode(z2)
            pv = masked_mean((rna - masked_mean(rna, v2)[:, None, :]).square(), v2)
            tv = masked_mean((obs2["target"]["x"] - masked_mean(obs2["target"]["x"], obs2["target"]["valid"])[:, None, :]).square(),
                             obs2["target"]["valid"])
            panel = obs2["target"]["observed"].any(1)
            results[name]["var"].append(float((((torch.log1p(pv) - torch.log1p(tv)) ** 2) * panel[None, :]).sum()
                                              / panel.sum().clamp_min(1)))
            # shape-sensitive in latent space: energy distance between arm points and real mid points
            pa, pb = z2[0][v2[0]], z_mid[0][v_mid[0]]
            pa = pa[torch.randperm(len(pa))[:256]]
            pb = pb[torch.randperm(len(pb))[:256]]
            d_ab = torch.cdist(pa, pb).mean()
            d_aa = torch.cdist(pa, pa).mean()
            d_bb = torch.cdist(pb, pb).mean()
            results[name]["cov"].append(float(2 * d_ab - d_aa - d_bb))
            results[name]["disp"].append(float(((pred_end - pred_mid - d_true) ** 2).mean()))
            if name in ("C0", "C1", "C2", "C5", "C7"):
                mean_match[name].append(float((pred_mid - anchor1[0]).norm() / anchor1[0].norm().clamp_min(1e-9)))
        if count % 20 == 0:
            print(f"  {count}/{len(idx)}")

    summary = {"assets": {"manifest": str(evidence / "split_manifest.json"), "digest": DIGEST,
                          "checkpoint": str(checkpoint), "flows": str(flows_path),
                          "flows_sha256": flow_sha, "points": n, "draws": args.draws,
                          "evaluated": int(len(idx)), "fit_rows": int(fit.sum()),
                          "seed": args.seed},
               "coordinate": "calibrated latent space, decode-space RNA mean",
               "arms": {}}
    for name, res in results.items():
        summary["arms"][name] = {"abs_mse": float(np.mean(res["abs"])),
                                 "disp_mse": float(np.mean(res["disp"])),
                                 "var_mse": float(np.mean(res["var"])),
                                 "energy_to_mid": float(np.mean(res["cov"])),
                                 "abs_per_window": res["abs"], "disp_per_window": res["disp"]}
    base = summary["arms"]["C5"]["abs_mse"]
    for name in summary["arms"]:
        summary["arms"][name]["gain_vs_C5"] = float((base - summary["arms"][name]["abs_mse"]) / base)
    vb = summary["arms"]["C5"]["var_mse"]
    eb = summary["arms"]["C5"]["energy_to_mid"]
    for name in summary["arms"]:
        summary["arms"][name]["var_gain_vs_C5"] = float((vb - summary["arms"][name]["var_mse"]) / vb)
        summary["arms"][name]["energy_vs_C5"] = float(summary["arms"][name]["energy_to_mid"] - eb)
    summary["mean_match_rel"] = {k: (float(np.max(v)) if v else None) for k, v in mean_match.items()}
    summary["elapsed_s"] = round(time.monotonic() - started, 1)
    (args.out / "e01_report.json").write_text(json.dumps(summary, ensure_ascii=False), encoding="utf-8")
    print("\narm  abs_mse   disp_mse   gain_vs_C5   mean_match(max)")
    for name in results:
        a = summary["arms"][name]
        mm = summary["mean_match_rel"].get(name)
        print(f"{name:3s} {a['abs_mse']:.6f}  {a['disp_mse']:.6f}  {a['gain_vs_C5']:+.4f}"
              + (f"     {mm:.2e}" if mm is not None else ""))


if __name__ == "__main__":
    main()
