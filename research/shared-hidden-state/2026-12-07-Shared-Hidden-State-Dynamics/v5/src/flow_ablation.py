"""Train original LatentFlow and a future-state-only memory arm on measured natural edges."""
import argparse
import copy
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn.functional import pad

from src.world.blocks import masked_mean
from src.world.data import Archive
from src.world.trajectory import load_stepper


def memory_from_state(anchor, world):
    tokens = pad(anchor, (0, world.config.width - world.config.latent))
    return tokens[:, None].expand(-1, world.config.slots + 1, -1).contiguous()


def moments(world, flow, anchor, memory, noise):
    residual = flow.sample(memory, noise.shape[1], steps=8, noise=noise)
    residual = (residual - residual.mean(1, keepdim=True)) * math.sqrt(noise.shape[1] / (noise.shape[1] - 1))
    x = world.decode(anchor[:, None] + residual)
    return x.mean(1), x.var(1, unbiased=False)


def distribution_metrics(draws, target):
    """Energy score with distinct sample pairs and a fixed observed feature mask."""
    scale = math.sqrt(target.shape[1])
    between = torch.cdist(draws, target).mean() / scale
    within = torch.pdist(draws).mean() / scale
    error = draws.mean(0) - target.mean(0)
    variance_error = draws.var(0, unbiased=False) - target.var(0, unbiased=False)
    return dict(energy_score=(between - .5 * within).item(),
                mean_mse=error.square().mean().item(),
                variance_mse=variance_error.square().mean().item())


def run(prior, match_code, out, steps, replay=None):
    sys.path[:0] = [str(prior / 'code'), str(match_code)]
    import probe
    from matched_rollout import strict_rows

    started = time.monotonic()
    torch.manual_seed(7)
    torch.set_num_threads(2)
    rng = np.random.default_rng(7)
    evidence = prior / 'evidence'
    frozen = json.loads((evidence / 'split_manifest.json').read_text())
    assert probe.digest(evidence / 'split_manifest.json') == '334c32042a0cb19814dd514169a97dfebe382299d92219c89fc17440d722df17'
    source = Path(frozen['source']) / 'edges.npz'
    assert probe.digest(source) == frozen['checksums']['edges.npz']
    checkpoint = evidence / 'native-baseline/transition.pt'
    model, _, stats = load_stepper(checkpoint, 'cuda')
    world = model.world.eval()
    world.requires_grad_(False)
    archive = Archive(source, 'endpoint')
    fit = np.array([r['edge_index'] for r in frozen['edges'] if r['role'] == 'fit'])
    assert set(fit).issubset(set(archive.indices('train')))
    native, state_only = (copy.deepcopy(world.flow).requires_grad_(True) for _ in range(2))
    networks = {'native': native, 'state_only': state_only}
    optimizers = {name: torch.optim.AdamW(net.parameters(), lr=3e-4) for name, net in networks.items()}
    timeline = []

    @torch.no_grad()
    def batch(ix):
        obs = archive.batch(ix, stats, 'cuda')
        cond = obs['condition']
        info, memory = world._condition(obs['source'], model.action(cond), model.reference(cond), 'pretreatment')
        target = obs['target']
        valid = target['valid']
        ty = world.normalize(world.encode(target))
        residual = ty - masked_mean(ty, valid)[:, None]
        return info['mean'], memory, target, residual

    if replay:
        weights = torch.load(replay, map_location='cuda', weights_only=True)
        for key, network in networks.items():
            network.load_state_dict(weights[key])
            network.eval()
        with torch.no_grad():
            variances = []
            for start in range(0, len(fit), 8):
                _, _, target, residual = batch(fit[start:start+8])
                variances.append(masked_mean(residual.square(), target['valid']))
            gaussian_scale = torch.cat(variances).mean(0).sqrt()

    for step in range(1, 1 if replay else steps + 1):
        ia = rng.choice(fit, size=8, replace=False)
        anchor, actual, target, residual = batch(ia)
        valid = target['valid']
        noise = torch.randn_like(residual)
        tau = torch.rand_like(noise[..., :1])
        rt = (1 - tau) * noise + tau * residual
        row = {'step': step}
        for arm, memory in (('native', actual), ('state_only', memory_from_state(anchor, world))):
            net, opt = networks[arm], optimizers[arm]
            velocity = net(rt, tau, memory)
            loss = (velocity - residual + noise).square()[valid].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            if not torch.isfinite(grad):
                raise FloatingPointError(arm)
            opt.step()
            row[arm] = [loss.item(), grad.item()]
        if step == 1 or step % 100 == 0 or step == steps:
            timeline.append(row)
            print(json.dumps(row), flush=True)
    out.mkdir(parents=True, exist_ok=False)
    if not replay:
        torch.save({key: net.state_dict() for key, net in networks.items()}, out / 'flows.pt')
    with np.load(evidence / 'development-final/predictions.npz') as dev, np.load(evidence / 'historical-7/predictions.npz') as hist:
        take = strict_rows(dev, hist)
        take = take[hist['role'][take] != 'fit']
        paths = hist['edge'][take].copy()
        alternate = hist['edge'][hist['current_swap'][0, take]].copy()
    rows = {r['edge_index']: r for r in frozen['edges']}
    assert all(probe.time_key(rows[i]) == probe.time_key(rows[j]) for i, j in zip(paths, alternate))
    records = []
    with torch.no_grad():
        for start in range(0, len(paths), 8):
            ix, swap = paths[start:start+8], alternate[start:start+8]
            anchor, mem, target, _ = batch(ix)
            other_anchor, other_mem, _, _ = batch(swap)
            w = world.config.slots
            swap_slots = torch.cat((other_mem[:, :w], mem[:, w:]), 1)
            noise = torch.randn((len(ix), 64, world.config.latent), device='cuda')
            observed = target['observed'].any(1)
            y = masked_mean(target['x'], target['valid'])
            var = masked_mean((target['x'] - y[:, None]).square(), target['valid'])
            base = world.decode(anchor)
            predictions = {'deterministic': (base, torch.zeros_like(base))}
            iid_draws = {}
            if replay:
                iid_draws = {
                    'deterministic': base[:, None].expand(-1, noise.shape[1], -1),
                    'diagonal_gaussian': world.decode(anchor[:, None] + noise * gaussian_scale),
                }
            for name, flow, state, memory in (
                    ('native', native, anchor, mem), ('swap_slots', native, anchor, swap_slots),
                    ('swap_anchor', native, other_anchor, mem),
                    ('state_only', state_only, anchor, memory_from_state(anchor, world))):
                if replay:
                    iid_draws[name] = world.decode(state[:, None] + flow.sample(memory, noise.shape[1], steps=8, noise=noise))
                else:
                    predictions[name] = moments(world, flow, state, memory, noise)
            for i, (edge, donor_edge) in enumerate(zip(ix, swap)):
                r = rows[edge]
                rec = dict(edge=int(edge), swapped_edge=int(donor_edge), role=r['role'],
                           group=r['group_id'], trajectory=r['trajectory_id'], component=r['component'])
                mask = observed[i]
                if replay:
                    true_cells = target['x'][i, target['valid'][i]][:, mask]
                    for name, draws in iid_draws.items():
                        rec[name] = distribution_metrics(draws[i, :, mask], true_cells)
                else:
                    for name, (mean, variance) in predictions.items():
                        rec[name] = dict(mean_mse=(mean[i, mask] - y[i, mask]).square().mean().item(),
                                         variance_mse=(variance[i, mask] - var[i, mask]).square().mean().item(),
                                         change_vs_native=(mean[i, mask] - predictions['native'][0][i, mask]).square().mean().item())
                records.append(rec)
    result = dict(device=torch.cuda.get_device_name(), steps=0 if replay else steps, fit_edges=len(fit),
                  elapsed_seconds=time.monotonic() - started, torch=torch.__version__,
                  parameters_per_flow=sum(p.numel() for p in native.parameters()), seed=7,
                  inherited_checkpoint_sha256=sha256(checkpoint.read_bytes()).hexdigest(),
                  curve=timeline, metrics=records)
    if replay:
        result['flow_checkpoint_sha256'] = sha256(replay.read_bytes()).hexdigest()
        result['sampling'] = '64 iid latent draws shared across arms; no recentering'
    (out / 'flow.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prior', type=Path, default=Path('/root/autodl-tmp/lw_protocol_20261207'))
    p.add_argument('--match-code', type=Path, default=Path('/root/autodl-tmp/lw_state_002/code'))
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=700)
    p.add_argument('--replay', type=Path)
    args = p.parse_args()
    run(args.prior, args.match_code, args.out, args.steps, args.replay)
