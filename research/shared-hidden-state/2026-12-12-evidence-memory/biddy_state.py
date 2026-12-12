"""Differentiable Biddy paths using the original frozen native source snapshot."""
from hashlib import sha256
import json
from pathlib import Path
import sys

import torch


OLD = Path('/root/autodl-tmp/lcw_core_transport.bwEjGOBH/native')
# Archived locked.sha256 and native-source.sha256.
LOCK = {
    'native.py': '47f34291098409644fda8abd8b346de385ece0baa5afd3ad2117bcd8c13a4bcb',
    'code/src/world/model.py': 'f79c5fd030401f444177ab1642d6ada8ee107aa3655fc536aa7a1ddc62ab5d56',
    'code/src/world/config.py': '69dda8a9e4f50594426560859f07ac7abcd0dc37048202b4d956be20a3295864',
    'code/src/world/transition.py': '008a3104e2887a0b0798f93bc4ebaf4861f8481ad486a30d10362bbaa7716a7b',
}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _native():
    for file, expected in LOCK.items():
        if digest(OLD/file) != expected:
            raise RuntimeError(f'archived source mismatch: {file}')
    # native.py prepends its code and clone-library paths and imports a
    # different forecast module. Leave EM12's search order and name intact.
    paths = sys.path.copy()
    previous = sys.modules.pop('forecast', None)
    try:
        sys.path.insert(0, str(OLD))
        import native
    finally:
        sys.path[:] = paths
        sys.modules.pop('forecast', None)
        if previous is not None:
            sys.modules['forecast'] = previous
    for file in LOCK:
        key = file.removeprefix('code/').removesuffix('.py').replace('/', '.')
        if Path(sys.modules[key].__file__).resolve() != (OLD/file).resolve():
            raise RuntimeError(f'wrong source for {key}, import biddy_state first in a fresh process')
    return native.FateWorld


FateWorld = _native()


def _path(model, x, mode, change=None, observed=None):
    if mode not in ('roll', 'direct', 'reset', 'static', 'reverse'):
        raise ValueError('unknown path')
    if (change is not None and observed is not None) or (
            mode != 'roll' and (change is not None or observed is not None)):
        raise ValueError('only roll allows one cut substitution')
    n = len(x)
    if x.shape != (n, 128) or (observed is not None and observed.shape != x.shape):
        raise ValueError('expected one 128-gene vector per origin')
    if change is not None and change.shape != (n, 12):
        raise ValueError('expected one 12-dimensional displacement per origin')
    world = model.world
    action = x.new_zeros((n, 1, 4))
    event = torch.zeros(n, device=x.device, dtype=torch.long)

    def encode(a, hour):
        values = a[:, None, :]
        return world.initial_state(dict(x=values, observed=torch.ones_like(values, dtype=torch.bool),
            valid=torch.ones((n, 1), dtype=torch.bool, device=x.device),
            source_time_hours=x.new_full((n,), hour)))

    def advance(s, hours):
        return world.rollout(s, [action], [action], elapsed_hours=[x.new_full((n,), hours)],
                             events=[event])[0]

    start = encode(x, 216.)
    z0 = world.state_mean(start)
    if mode == 'static':
        cut = end = start
        predicted = z12 = z28 = z0
    else:
        first = 384. if mode == 'reverse' else 72.
        cut = encode(observed, 288.) if observed is not None else advance(start, first)
        predicted = world.state_mean(cut)
        z12 = predicted
        if mode == 'reset':
            z12 = z0
        elif change is not None:
            z12 = z0 + change
        # A single valid support point makes the mean the whole latent state.
        # Feed this exact tensor back so its downstream derivative is observable.
        cut = dict(cut, z=z12[:, None, :])
        end = advance(start, 456.) if mode == 'direct' else advance(cut, 456.-first)
        z28 = world.state_mean(end)
    return dict(z0=z0, z12=z12, z28=z28, predicted=predicted), (start, cut, end)


def states(model, x, mode='roll', change=None, observed=None):
    """Return states in calibrated coordinates. Inputs use the same training-fold scaling.

    predicted is the pre-intervention first prediction for a common auxiliary loss.
    In an observed restart it is the newly encoded D12 state. In reverse, both
    first-step keys refer to D25 and cannot be scored as a D12 measurement.
    """
    return _path(model, x, mode, change, observed)[0]


def restore(j):
    """Load a historical outer fit. No test targets or prediction archive are read."""
    folder = OLD/'frozen'/f'Biddy-D9-fold{j}'
    p = torch.load(folder/'native.pt', map_location='cpu', weights_only=True)
    cfg = json.loads((folder/'config.json').read_text())
    assert (p['g'], p['k']) == (128, 3)
    assert tuple(p['timing']) == tuple(cfg['hours']) == (216., 672.)
    assert p['xmean'].shape == p['xstd'].shape == (128,) and (p['xstd'] > 0).all()
    model = FateWorld(128, 3).to(device='cpu', dtype=p['weights']['readout.weight'].dtype)
    model.load_state_dict(p['weights'], strict=True)
    return model.eval(), p['xmean'], p['xstd'], cfg


def check():
    """CPU-only checks on synthetic normalized inputs against each saved native fit."""
    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(8821)
    clocks = dict(roll=[216, 288, 672], direct=[216, 288, 672], reset=[216, 288, 672],
                  reverse=[216, 600, 672], static=[216]*3)
    errors, folds, sources = {}, {}, dict(LOCK)

    def same(key, a, b):
        torch.testing.assert_close(a, b, atol=2.e-6, rtol=1.e-6)
        errors[key] = max(errors.get(key, 0.), float((a-b).abs().max()))

    for j in range(5):
        model, _, _, _ = restore(j)
        for block in model.world.modules():
            name = type(block).__module__
            if name.startswith('src.'):
                path = Path(sys.modules[name].__file__).resolve()
                assert path.is_relative_to((OLD/'code/src').resolve())
                sources[str(path.relative_to(OLD.resolve()))] = digest(path)
        x, obs = torch.randn(2, 4, 128, generator=rng, dtype=model.readout.weight.dtype)
        with torch.no_grad():
            results = {}
            for mode, expected in clocks.items():
                z, path = _path(model, x, mode)
                assert all(v.shape == (len(x), 12) and torch.isfinite(v).all() for v in z.values())
                for s, hour in zip(path, expected):
                    assert (s['source_time_hours'] == hour).all()
                results[mode] = z
            logits, end, origin = model(x, 216., 672.)
            direct, roll, reset = (results[k] for k in ('direct', 'roll', 'reset'))
            same('origin', direct['z0'], origin)
            same('native_endpoint', direct['z28'], end)
            same('native_logits', model.readout(direct['z28']), logits)
            same('common_cut', direct['z12'], roll['z12'])
            same('reset_auxiliary', reset['predicted'], roll['z12'])
            same('reset_origin', reset['z12'], origin)
            zero = states(model, x, change=torch.zeros_like(origin))
            same('zero_reset', zero['z28'], reset['z28'])
            restored = states(model, x, change=roll['z12']-origin)
            same('own_change', restored['z28'], roll['z28'])
            seen = states(model, x, observed=obs)
            _, later, middle = model(obs, 288., 672.)
            same('observed_cut', seen['z12'], middle)
            same('observed_endpoint', seen['z28'], later)

        with torch.enable_grad():
            for mode in ('roll', 'direct'):
                z = states(model, x, mode)
                grad, = torch.autograd.grad(z['z28'][:, 0].sum(), z['z12'], allow_unused=True)
                if mode == 'roll':
                    assert grad is not None and torch.isfinite(grad).all() and grad.abs().max() > 0
                    norm = float(grad.norm())
                else:
                    assert grad is None
        folder = OLD/'frozen'/f'Biddy-D9-fold{j}'
        folds[j] = dict(weights=digest(folder/'native.pt'), config=digest(folder/'config.json'),
                        roll_cut_grad_norm=norm, direct_cut_grad_absent=True)
    report = dict(script=digest(Path(__file__)), source=sources, hours=clocks, folds=folds,
                  max_abs=errors, synthetic_inputs=True, held_labels_read=False)
    Path('evidence/biddy_state_check.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    return report


if __name__ == '__main__':
    check()
