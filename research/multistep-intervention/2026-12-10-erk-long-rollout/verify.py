"""Replay the archived ERK forecasts on the server using minute-indexed observations."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


PATTERN = np.array([int(bit) for bit in '1011010011110000101'])
METHODS = ('open', 'swap', 'common', 'skip', 'restart', 'carry', 'direct',
           'direct_no_clock', 'restart_direct')


def read_panel(raw, rep, view):
    prefix = f'r{rep}_'
    light, time, signal = (raw[prefix + key] for key in ('light', 'time', 'y'))
    np.testing.assert_array_equal(np.diff(time), 1)
    bits = PATTERN if view == 1 else 1 - PATTERN
    first = np.flatnonzero(light)[0] - 10 * np.flatnonzero(bits)[0]
    np.testing.assert_array_equal(np.flatnonzero(light), first + 10 * np.flatnonzero(bits))
    minutes = first + 10 * np.arange(20)[:, None] - np.array([1, 5, 11])
    assert minutes.min() >= 0 and minutes.max() < signal.shape[1]
    return signal[:, minutes].transpose(1, 0, 2).astype(float), bits


def read_linear(weights, name, x):
    return ((x - weights[name + '_mean']) / weights[name + '_scale']
            @ weights[name + '_weight'] + weights[name + '_bias'])


def rollout(weights, state, actions):
    # The selected legacy design contains groups 1, 2, 5, 6, 7, 8.
    # Group 8 changed the training examples. Group 6 anchors the output on x[:, 0].
    for bit in actions:
        level, near, far = state.T
        short, long = level - near, level - far
        a = np.full(len(level), bit)
        features = np.column_stack((level, a, short, long, a * level, a * short,
                                    a * long, short**2, long**2, short * long,
                                    np.tanh(100 * short * long)))
        update = read_linear(weights, 'old_step', features)
        state = np.column_stack((level[:, None] + update, level))
    return state


def reference_changes(training, weights, horizon, cut):
    references = {}
    all_changes = []
    for states, actions in training:
        for slot in range(20 - horizon):
            measured = np.hstack((states[slot], states[slot + cut], states[slot + horizon, :, :2]))
            source = states[slot, np.isfinite(measured).all(1)]
            prefix = tuple(actions[slot:slot + cut])
            delta = (rollout(weights, source, prefix) - source[:, :1]).mean(0)
            references.setdefault(prefix, []).append(delta)
            all_changes.append(delta)
    return {k: np.mean(v, axis=0) for k, v in references.items()}, np.mean(all_changes, axis=0)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def direct_prediction(weights, label, start, actions, slot, clock):
    level, near, far = start.T
    d, e = level - near, level - far
    shape = np.column_stack((level, d, e, d*d, e*e, d*e))
    actions = np.broadcast_to(actions, (len(start), len(actions)))
    columns = [shape, actions, actions[:, 1:] * actions[:, :-1]]
    columns.extend(actions * column[:, None] for column in shape.T)
    if clock:
        timecode = np.zeros((len(start), 20))
        timecode[:, 0] = slot / 18
        timecode[:, slot + 1] = 1
        columns.append(timecode)
    return start[:, :1] + read_linear(weights, label, np.column_stack(columns))


def verify(legacy, out):
    receipts = {'horizons': {}, 'sha256': {}}
    maxima = {}
    checked = {}
    nonfinite = {}

    def check(name, expected, actual):
        expected = np.asarray(expected, dtype=float)
        arr = np.asarray(actual, dtype=float)
        assert expected.shape == arr.shape, name
        if name in ('group_score', 'view_score'):
            # Non-finite summary scores are represented by JSON null.
            expected = np.where(np.isfinite(expected), expected, np.nan)
        np.testing.assert_allclose(arr, expected, rtol=1e-8, atol=1e-9, equal_nan=True, err_msg=name)
        mask = np.isfinite(expected)
        if mask.any():
            delta = np.abs(expected[mask] - arr[mask]).max()
            maxima[name] = max(maxima.get(name, 0.), float(delta))
        checked[name] = checked.get(name, 0) + arr.size
        nonfinite[name] = nonfinite.get(name, 0) + int((~mask).sum())

    frozen = json.loads((legacy / 'development.json').read_text(encoding='utf-8'))
    assert set(frozen['kept']) == {1, 2, 5, 6, 7, 8}
    manifest = json.loads((out / 'summary.json').read_text(encoding='utf-8'))
    assert manifest['train_repeats'] == [1, 2, 3] and manifest['test_repeats'] == [4, 5]
    summaries = manifest['horizons']
    with (np.load(legacy / 'panel.npz', allow_pickle=False) as first,
          np.load(legacy / 'complement-panel.npz', allow_pickle=False) as second,
          np.load(out / 'predictions.npz', allow_pickle=False) as pred,
          np.load(out / 'weights.npz', allow_pickle=False) as weights):
        training = [read_panel(first, r, 1) for r in (1, 2, 3)]
        panels = {(r, v): read_panel(f, r, v) for r in (4, 5)
                  for v, f in ((1, first), (2, second))}
        for horizon, cut in ((4, 2), (8, 4), (12, 4)):
            tag = f'h{horizon}_'
            archive = {key[len(tag):]: pred[key] for key in pred.files if key.startswith(tag)}
            info = archive['info']
            assert info.ndim == 2 and info.shape[1] == 4 and np.issubdtype(info.dtype, np.integer)
            assert len(np.unique(info, axis=0)) == len(info)
            assert {tuple(v) for v in info[:, :2]} == set(panels)
            summary = summaries[str(horizon)]
            assert summary['cut'] == cut and summary['n_test'] == len(info)
            scores = summary['scores']
            assert set(METHODS).issubset(scores)
            reference, default = reference_changes(training, weights, horizon, cut)
            by_view = {1: [], 2: []}
            support = {}
            train_codes = {tuple(PATTERN[s:s + horizon]) for s in range(20 - horizon)}
            tail_len = horizon - cut
            train_tails = {tuple(PATTERN[s:s + tail_len]) for s in range(20 - tail_len)}
            train_aligned_tails = {seq[cut:] for seq in train_codes}
            for (rep, view), (states, bits) in panels.items():
                group = f'r{rep}_v{view}'
                mask = (info[:, 0] == rep) & (info[:, 1] == view)
                assert set(info[mask, 2]) == set(range(20 - horizon))
                squared = {m: [] for m in METHODS}
                full_hits = tail_hits = aligned_tail_hits = 0
                for slot in range(20 - horizon):
                    rows = np.flatnonzero(mask & (info[:, 2] == slot))
                    rows = rows[np.argsort(info[rows, 3])]
                    ids = info[rows, 3]
                    observed_values = np.column_stack((states[slot], states[slot + cut],
                                                       states[slot + horizon, :, :2]))
                    np.testing.assert_array_equal(ids, np.flatnonzero(np.isfinite(observed_values).all(1)))
                    actions = bits[slot:slot + horizon]
                    start = states[slot, ids]
                    observed = states[slot + cut, ids]
                    truth = states[slot + horizon, ids, :2]
                    np.testing.assert_array_equal(archive['actions'][rows],
                                                  np.broadcast_to(actions, (len(ids), horizon)))
                    mid = rollout(weights, start, actions[:cut])
                    offset = mid - start[:, :1]
                    shifted = offset[np.arange(len(ids)) - 1] + start[:, :1]
                    common = reference.get(tuple(actions[:cut]), default) + start[:, :1]
                    states_to_check = {'start': start, 'observed_mid': observed, 'predicted_mid': mid,
                                       'swapped_mid': shifted, 'common_mid': common, 'truth': truth}
                    for name, value in states_to_check.items():
                        check(name, value, archive[name][rows])
                    tail = actions[cut:]
                    for method, source in [('open', mid), ('swap', shifted), ('common', common),
                                           ('restart', observed), ('skip', start)]:
                        check(method, rollout(weights, source, tail)[:, :2], archive[method][rows])
                    check('carry', np.repeat(start[:, :1], 2, axis=1), archive['carry'][rows])
                    for method, src, bits_in, index in [('direct', start, actions, slot),
                                                        ('direct_no_clock', start, actions, slot),
                                                        ('restart_direct', observed, tail, slot + cut)]:
                        p = direct_prediction(weights, tag + method, src, bits_in, index,
                                              clock=method != 'direct_no_clock')
                        check(method, p, archive[method][rows])
                    for method in METHODS:
                        squared[method].append(((archive[method][rows] - truth)**2).mean(axis=0))
                    full_hits += tuple(actions) in train_codes
                    tail_hits += tuple(tail) in train_tails
                    aligned_tail_hits += tuple(tail) in train_aligned_tails
                group_scores = {}
                for method, values in squared.items():
                    group_scores[method] = (np.sqrt(values).mean(), np.mean(values))
                    saved = scores[method]['by_group'][group]
                    check('group_score', group_scores[method], [saved['rmse'], saved['mse']])
                    assert saved['slots'] == 20 - horizon and saved['rows'] == mask.sum()
                    assert saved['finite_rows'] == np.isfinite(archive[method][mask]).all(1).sum()
                by_view[view].append(group_scores)
                assert summary['support']['full']['by_view'][str(view)]['matched_slots'] == full_hits
                assert summary['support']['suffix']['by_view'][str(view)]['matched_slots'] == aligned_tail_hits
                support[group] = dict(windows=20 - horizon, seen_complete=full_hits,
                                      suffix_seen_anywhere_in_schedule=tail_hits,
                                      suffix_seen_in_training_suffix_position=aligned_tail_hits,
                                      tracked_cells=int(states.shape[1]), rows=int(mask.sum()))
            for view, repeats in by_view.items():
                for method in METHODS:
                    score = np.mean([rep[method] for rep in repeats], axis=0)
                    saved = scores[method]['by_view'][str(view)]
                    check('view_score', score, [saved['rmse'], saved['mse']])
            receipts['horizons'][str(horizon)] = support
    for path in [legacy / 'development.json', legacy / 'panel.npz', legacy / 'complement-panel.npz',
                 out / 'summary.json', out / 'predictions.npz', out / 'weights.npz']:
        receipts['sha256'][path.name] = sha256(path)
    assert receipts['sha256']['panel.npz'] == frozen['panel_sha256']
    receipts.update(max_abs_error=maxima, checked_values=checked, nonfinite_values=nonfinite,
                    independent_test_repeats=[4, 5])
    (out / 'verification.json').write_text(json.dumps(receipts, indent=2, allow_nan=False) + '\n',
                                           encoding='utf-8')
    return receipts


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--legacy', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    result = verify(args.legacy, args.out)
    print('Checked values', sum(result['checked_values'].values()), 'maximum error',
          max(result['max_abs_error'].values()))
