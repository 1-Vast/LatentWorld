"""Held inter-pulse durations at fixed forecast length on minute-resolved ERK-KTR panels."""
import argparse
import hashlib
import json
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


SPAN = 32
POST = (2, 5, 8)
MIN_GAP = 11
SUPPORT_RADIUS = 5
RIDGE = .01
TAU_SLOW, TAU_FAST = 16., 3.
PEAK_MIN = np.log(TAU_SLOW / TAU_FAST) / (1 / TAU_FAST - 1 / TAU_SLOW)
PEAK_SCALE = np.exp(-PEAK_MIN / TAU_SLOW) - np.exp(-PEAK_MIN / TAU_FAST)
GAINS = (0., -.35, .35, -.75, .75)
MCF = {'min10_optmean_rep1': '2020-01-31', 'min10_optmean_rep2': '2021-04-06',
       'min20_optmean_rep1': '2019-11-14', 'min20_optmean_rep2': '2019-11-09'}
BEAS = ('2024-10-22', '2024-11-27', '2024-12-23', '2025-02-04')
METHODS = ('carry', 'flow_real', 'flow_index', 'flow_trait', 'flow_index_trait',
           'flow_state', 'flow_index_state', 'flow_full', 'flow_index_full',
           'flow_wrong_refit', 'flow_clock_swapped', 'direct_fir', 'direct_minutes', 'direct_index')
FLOW_METHODS = tuple(m for m in METHODS if m.startswith('flow'))
STAGES = ('midway', 'pre_second', 'post_2', 'post_5', 'post_8')


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass
class Event:
    study: str
    day: str
    well: int
    second: int
    gap: int
    wrong: int
    x: np.ndarray
    y: np.ndarray


def read_field(path, study, day, well):
    with np.load(path, allow_pickle=False) as f:
        t, u, y, ids = (f[k] for k in ('time', 'light', 'y', 'track'))
    if (t.ndim != 1 or not np.all(t == t.astype(int)) or not np.all(np.diff(t) == 1)
            or u.shape != t.shape or not np.isin(u, (0, 1)).all()
            or y.shape != (len(ids), len(t)) or len(np.unique(ids)) != len(ids)):
        raise ValueError(f'Invalid minute, action or cell panel in {path}')
    pulses = np.flatnonzero(u)
    tick_hash = hashlib.sha256(np.asarray(t[pulses], dtype='<i8').tobytes()).hexdigest()
    candidates = []
    for j in range(1, len(pulses)):
        p, s = map(int, pulses[j-1:j+1]); o = s - SPAN; g = s - p
        if (MIN_GAP <= g < SPAN and o >= 10 and s + max(POST) < len(t)
                and u[o:s+max(POST)+1].sum() == 2):
            candidates.append((o, p, s, g))
    # The frozen cell amplitude uses only completed earlier, isolated excursions.
    quiet = [int(p) for p in pulses if p >= 1 and p + 7 < len(t) and not u[p+1:p+8].any()]
    events, log = [], []
    for o, p, s, g in candidates:
        past = np.array([v for v in quiet if v + 7 < o], dtype=int)
        trait = np.full(len(y), np.nan)
        if len(past):
            excursion = y[:, past+7].astype(float) - y[:, past-1]
            count = np.isfinite(excursion).sum(axis=1)
            np.divide(np.nansum(excursion, axis=1), count, out=trait, where=count > 0)
        pre = y[:, o-10:o+1]
        baseline = np.full(len(y), np.nan)
        valid = np.isfinite(pre).sum(axis=1) >= 5
        if valid.any():
            baseline[valid] = np.nanmedian(pre[valid], axis=1)
        at = y[:, o].astype(float)
        x = np.column_stack((baseline, at-baseline, at-y[:, o-4], at-y[:, o-10], trait))
        target = y[:, [p+g//2, s-1, *(s+v for v in POST)]].astype(float)
        inputs = np.isfinite(x).all(axis=1)
        ok = inputs & np.isfinite(target).all(axis=1)
        log.append([int(t[s]), g, len(past), int(inputs.sum()), int(ok.sum())])
        if ok.any():
            events.append(Event(study, day, well, int(t[s]), g, g, x[ok], target[ok]))
    return events, dict(day=day, well=well, panel_sha256=sha(path), pulse_minutes_sha256=tick_hash,
                        pulses=len(pulses), tracks=len(ids), eligible_geometry=len(candidates),
                        covered_events=len(events), events=log)


def load_panels(root):
    fields = [(root/'irregular'/(name+'.npz'), 'MCF10A', day, 1) for name, day in MCF.items()]
    for day in BEAS:
        for well, sub in ((1, Path('')), (2, Path('rep2'))):
            fields.append((root/'beas'/sub/(day+'.npz'), 'BEAS2B', day, well))
    events, audit = [], {'MCF10A': [], 'BEAS2B': []}
    for path, study, date, well in fields:
        group, entry = read_field(path, study, date, well)
        events.extend(group); audit[study].append(entry)
    if len({a['pulse_minutes_sha256'] for a in audit['BEAS2B']}) != 1:
        raise ValueError('BEAS control wells do not match the recorded shared schedule')
    if len({a['pulse_minutes_sha256'] for a in audit['MCF10A']}) != 4:
        raise ValueError('MCF10A panels do not provide four distinct recorded schedules')
    return events, audit


def permute_gaps(events):
    # Permute the actual scored gaps within one field and fold. Matching schedules
    # with matching eligible minutes receive identical permutations across wells/days.
    fields = defaultdict(list)
    for e in events:
        fields[e.day, e.well].append(e)
    result = []
    for group in fields.values():
        group.sort(key=lambda e: e.second)
        schedule = np.array([(e.second, e.gap) for e in group], dtype='<i8')
        rng = np.random.default_rng(int(hashlib.sha256(schedule.tobytes()).hexdigest()[:12], 16))
        order = rng.permutation(len(group)); wrong = np.empty(len(group), dtype=int)
        wrong[order] = schedule[np.roll(order, 1), 1]
        result.extend(replace(e, wrong=int(v)) for e, v in zip(group, wrong))
    return result


def stack(events):
    day_wells = defaultdict(set)
    counts = Counter((e.day, e.well) for e in events)
    for e in events:
        day_wells[e.day].add(e.well)
    w = [np.full(len(e.x), 1 / (len(day_wells) * len(day_wells[e.day])
                 * counts[e.day, e.well] * len(e.x))) for e in events]
    lens = [len(e.x) for e in events]
    return dict(x=np.vstack([e.x for e in events]), y=np.vstack([e.y for e in events]), w=np.concatenate(w),
                gap=np.repeat([e.gap for e in events], lens), wrong=np.repeat([e.wrong for e in events], lens))


def clock(batch, mode):
    if mode == 'index':
        return np.full_like(batch['gap'], SPAN//2)
    return batch[mode]


def flow_design(batch, mode, trait, gain, split=False):
    """First output column is known offset. Other columns multiply fitted linear coefficients."""
    b, r, d4, d10, past = batch['x'].T
    gap = clock(batch, mode); half = gap//2
    n = len(b); width = 1 + 4 + 1 + int(trait)
    slow = np.zeros((n, width)); fast = slow.copy()
    slow[:, 1:5] = fast[:, 1:5] = np.column_stack((np.ones(n), r, d4, d10))
    slow[:, 0] = r
    amp = np.zeros_like(slow); amp[:, 5] = 1.
    if trait:
        amp[:, 6] = past

    def advance(z, rate, minutes):
        return z * np.exp(-np.asarray(minutes).reshape(-1, 1) / rate)

    def decay(s, f, dt):
        return advance(s, TAU_SLOW, dt), advance(f, TAU_FAST, dt)

    def jump(s, f):
        amount = (amp + gain * (s-f)) / PEAK_SCALE
        return s + amount, f + amount

    slow, fast = jump(*decay(slow, fast, SPAN-gap))
    sh, fh = decay(slow, fast, half)
    if split:
        sp, fp = decay(sh, fh, gap-1-half)
        slow, fast = decay(sh, fh, gap-half)
    else:
        sp, fp = decay(slow, fast, gap-1)
        slow, fast = decay(slow, fast, gap)
    slow, fast = jump(slow, fast)
    states = [sh-fh, sp-fp]
    for k in POST:
        sk, fk = decay(slow, fast, k)
        states.append(sk-fk)
    design = np.stack(states, axis=1)
    return design[:, :, 0] + b[:, None], design[:, :, 1:]


def hats(t, knots):
    eye = np.eye(len(knots))
    return np.stack([np.interp(t, knots, col, left=0., right=0.) for col in eye], axis=-1)


def direct_design(batch, method):
    b, r, d4, d10, past = batch['x'].T; g = batch['gap']; n = len(g)
    base = np.column_stack((np.ones(n), r, d4, d10, past))
    if method != 'direct_fir':
        phi = hats(g, [10, 16, 22, 28, 32]) if method == 'direct_minutes' else np.ones((n, 1))
        return b[:, None], (base[:, :, None] * phi[:, None, :]).reshape(n, -1)
    from_second = np.column_stack((g//2-g, -np.ones(n), *(np.full(n, k) for k in POST)))
    t = SPAN + from_second
    trend = np.stack((np.ones_like(t), np.exp(-t/6), np.exp(-t/25)), axis=-1)
    drift = (base[:, None, :4, None] * trend[:, :, None, :]).reshape(n, len(STAGES), -1)
    knots = [0, 2, 5, 8, 12, 18, 25, 32, 42]
    fir = hats(from_second + g[:, None], knots) + hats(from_second, knots)
    return b[:, None], np.concatenate((drift, fir, fir * past[:, None, None]), axis=2)


def ridge(x, target, weights):
    gram = x.T @ (weights[:, None] * x)
    scale2 = np.diag(gram).copy(); scale2[scale2 < 1e-14] = 1.
    rhs = x.T @ (weights.reshape((-1,) + (1,)*(target.ndim-1)) * target)
    return np.linalg.solve(gram + RIDGE * np.diag(scale2), rhs)


def fit(train, method):
    if method == 'carry':
        return {}
    if method.startswith('direct'):
        offset, x = direct_design(train, method)
        if x.ndim == 2:
            return {'coef': ridge(x, train['y']-offset, train['w']).tolist()}
        params = {}
        candidates = [(0., offset, x)]
    else:
        mode = 'index' if 'index' in method else ('wrong' if 'wrong' in method else 'gap')
        trait = 'trait' in method or 'full' in method or 'wrong' in method
        feedback = 'state' in method or 'full' in method or 'wrong' in method
        params = dict(clock=mode, trait=trait)
        candidates = ((gain, *flow_design(train, mode, trait, gain)) for gain in (GAINS if feedback else (0.,)))
    best = None
    weights = np.repeat(train['w']/len(STAGES), len(STAGES))
    for gain, offset, x in candidates:
        coef = ridge(x.reshape(-1, x.shape[-1]), (train['y']-offset).ravel(), weights)
        loss = float(weights @ (offset + x @ coef - train['y']).ravel()**2)
        if best is None or loss < best[0]:
            best = loss, {**params, 'gain': gain, 'coef': coef.tolist()}
    return best[1]


def predict(batch, method, params, split=False):
    if method == 'carry':
        return np.broadcast_to(batch['x'][:, :2].sum(axis=1, keepdims=True), batch['y'].shape)
    if method.startswith('direct'):
        offset, x = direct_design(batch, method)
    else:
        offset, x = flow_design(batch, params['clock'], params['trait'], params['gain'], split=split)
    return offset + x @ np.asarray(params['coef'])


def observe_state(batch, params, predicted_mid, observed_mid):
    b, r, d4, d10, trait = batch['x'].T; coef = np.asarray(params['coef'])
    g = clock(batch, params['clock']); half = g//2
    fast = np.column_stack((np.ones(len(r)), r, d4, d10)) @ coef[:4]
    slow = r + fast
    amplitude = coef[4] + (trait*coef[5] if params['trait'] else 0.)

    def decay(s, f, dt):
        return s*np.exp(-dt/TAU_SLOW), f*np.exp(-dt/TAU_FAST)

    def jump(s, f):
        amount = (amplitude + params['gain']*(s-f)) / PEAK_SCALE
        return s + amount, f + amount

    slow, fast = jump(*decay(slow, fast, SPAN-g))
    slow, fast = decay(slow, fast, half)
    np.testing.assert_allclose(b+slow-fast, predicted_mid, rtol=1e-10, atol=1e-11)
    innovation = observed_mid - predicted_mid
    slow = slow + innovation/2; fast = fast - innovation/2
    np.testing.assert_allclose(b+slow-fast, observed_mid, rtol=1e-10, atol=1e-11)
    sp, fp = decay(slow, fast, g-1-half)
    slow, fast = jump(*decay(slow, fast, g-half))
    outputs = [b+sp-fp]
    for k in POST:
        sk, fk = decay(slow, fast, k); outputs.append(b+sk-fk)
    return np.column_stack(outputs)


def fold_fit(train, test):
    params, preds, updated, state_updates, algebra = {}, [], [], [], []
    for method in METHODS:
        if method == 'flow_clock_swapped':
            entry = {**params['flow_full'], 'clock': 'wrong'}
        else:
            entry = fit(train, method)
            resid = train['y'] - predict(train, method, entry)
            den = np.sum(train['w'] * resid[:, 0]**2)
            entry['residual_gain'] = ((train['w'] * resid[:, 0]) @ resid[:, 1:] / den
                                 if den > 1e-14 else np.zeros(len(STAGES)-1)).tolist()
        p = predict(test, method, entry)
        u = p[:, 1:] + (test['y'][:, :1]-p[:, :1]) * np.asarray(entry['residual_gain'])
        if method.startswith('flow'):
            composed = predict(test, method, entry, split=True)
            err = float(np.max(np.abs(p-composed)))
            np.testing.assert_allclose(composed, p, atol=1e-11, rtol=1e-11)
            unchanged = observe_state(test, entry, p[:, 0], p[:, 0])
            np.testing.assert_allclose(unchanged, p[:, 1:], atol=1e-11, rtol=1e-10)
            state_updates.append(observe_state(test, entry, p[:, 0], test['y'][:, 0]))
        else:
            err = 0.
        params[method] = entry; preds.append(p); updated.append(u); algebra.append(err)
    return params, np.stack(preds, axis=1), np.stack(updated, axis=1), np.stack(state_updates, axis=1), algebra


def score_events(test_events, test, pred, updated, state_updates, mode, parity, fold, records):
    i = 0
    for e in test_events:
        rows = slice(i, i+len(e.x)); i += len(e.x)
        y = test['y'][rows, None, :]; p = pred[rows]; u = updated[rows]
        response = y[:, :, 2:] - y[:, :, 1:2]
        gap_err = (p[:, :, 2:] - p[:, :, 1:2]) - response
        records.append(dict(mode=mode, study=e.study, day=e.day, well=e.well, second=e.second,
                            gap=e.gap, wrong=e.wrong, parity=parity, fold=fold, cells=len(e.x),
                            open_mse=((p-y)**2).mean(axis=0), updated_mse=((u-y[:, :, 1:])**2).mean(axis=0),
                            state_updated_mse=((state_updates[rows]-y[:, :, 1:])**2).mean(axis=0),
                            response_mse=(gap_err**2).mean(axis=0), response_error_mean=gap_err.mean(axis=0),
                            truth_mean=e.y.mean(axis=0), prediction_mean=p.mean(axis=0)))
    assert i == len(test['y'])


def summary(bank):
    result = {}
    for mode in np.unique(bank['mode']):
        result[mode] = {}
        for study in np.unique(bank['study']):
            m = (bank['mode'] == mode) & (bank['study'] == study)
            days, date_mse = {}, []
            for day in np.unique(bank['day'][m]):
                sel = m & (bank['day'] == day); wells, well_mse = {}, []
                for well in np.unique(bank['well'][sel]):
                    ix = np.flatnonzero(sel & (bank['well'] == well)); g = bank['gap'][ix]
                    op = bank['open_mse'][ix].mean(axis=0)
                    # Each gap has one mean per well; remove the well's mean response error over gaps.
                    ge = np.stack([bank['response_error_mean'][ix[g == d]].mean(axis=0) for d in np.unique(g)])
                    centered = ((ge-ge.mean(axis=0))**2).mean(axis=(0, 2))
                    state_mse = np.full(len(METHODS), np.nan)
                    state_mse[[METHODS.index(method) for method in FLOW_METHODS]] = (
                        bank['state_updated_mse'][ix, :, 1:].mean(axis=(0, 2)))
                    sq = np.column_stack((op[:, 2:].mean(axis=1), bank['response_mse'][ix].mean(axis=(0, 2)),
                          centered, op[:, 0], op[:, 1], bank['updated_mse'][ix, :, 1:].mean(axis=(0, 2)), state_mse))
                    wells[str(well)] = dict(events=len(ix), cell_events=int(bank['cells'][ix].sum()),
                                            gaps=np.unique(g).tolist(), wrong_changed=int((g != bank['wrong'][ix]).sum()))
                    well_mse.append(sq)
                dm = np.mean(well_mse, axis=0); date_mse.append(dm)
                days[str(day)] = dict(wells=wells, scores=table(dm))
            result[mode][study] = dict(days=days, macro=table(np.mean(date_mse, axis=0)))
    return result


def table(mse):
    names = ('post_rmse', 'response_rmse', 'gap_centered_rmse', 'mid_rmse', 'pre_second_rmse',
             'residual_updated_post_rmse', 'state_updated_post_rmse')
    return {m: {k: float(np.sqrt(max(v, 0.))) for k, v in zip(names, row) if np.isfinite(v)}
            for m, row in zip(METHODS, mse)}


def verify(out):
    fits = json.loads((out/'optical_duration_fits.json').read_text(encoding='utf8'))
    report = json.loads((out/'optical_duration_scores.json').read_text(encoding='utf8'))
    audit = json.loads((out/'optical_duration_audit.json').read_text(encoding='utf8'))['studies']
    with np.load(out/'optical_duration_events.npz', allow_pickle=False) as bank:
        if report['results'] != summary(bank) or bank['methods'].tolist() != list(METHODS):
            raise ValueError('Archived sufficient statistics disagree with reported scores')
        atoms = set(); spans = []
        for i, fold in enumerate(bank['fold']):
            spec = fits[str(fold)]; day, well = str(bank['day'][i]), int(bank['well'][i]); g = int(bank['gap'][i])
            assert day not in spec['train_days'] and g not in spec['train_gaps'] and g % 2 == spec['test_parity']
            assert spec['target_study'] == bank['study'][i] and spec['mode'] == bank['mode'][i]
            assert 0 < g-max(v for v in spec['train_gaps'] if v < g) <= SUPPORT_RADIUS
            assert 0 < min(v for v in spec['train_gaps'] if v > g)-g <= SUPPORT_RADIUS
            s = int(bank['second'][i]); atom = (spec['mode'], spec['target_study'], day, well, s)
            assert atom not in atoms; atoms.add(atom)
            field, = [a for a in audit[spec['target_study']] if a['day'] == day and a['well'] == well]
            event, = [row for row in field['events'] if row[0] == s]
            assert (event[1], event[-1]) == (g, bank['cells'][i])
            spans.extend(s+k-(s-SPAN) for k in POST)
        for fold in np.unique(bank['fold']):
            for day in np.unique(bank['day'][bank['fold'] == fold]):
                mask = (bank['fold'] == fold) & (bank['day'] == day)
                for well in np.unique(bank['well'][mask]):
                    f = mask & (bank['well'] == well)
                    np.testing.assert_array_equal(np.sort(bank['gap'][f]), np.sort(bank['wrong'][f]))
        groups = {k: {s: len(v['days']) for s, v in pair.items()} for k, pair in report['results'].items()}
        if set(groups) != {'within', 'transfer'} or any(v != {'BEAS2B': 4, 'MCF10A': 4} for v in groups.values()):
            raise ValueError('A study or held acquisition date is missing')
        receipt = dict(verified=True, folds=len(fits), unique_mode_field_events=len(atoms), study_days=groups,
                       origin_to_post_minutes=sorted(set(spans)), events_sha256=sha(out/'optical_duration_events.npz'),
                       fit_sha256=sha(out/'optical_duration_fits.json'), audit_sha256=sha(out/'optical_duration_audit.json'),
                       scores_sha256=sha(out/'optical_duration_scores.json'))
    save_json(out/'optical_duration_verification.json', receipt)


def run(args):
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        verify(out); return
    if args.panels is None:
        raise ValueError('--panels is required for reading the two studies')
    events, audit = load_panels(args.panels)
    save_json(out/'optical_duration_audit.json', dict(stages=STAGES, span=SPAN, post_minutes=POST, min_gap=MIN_GAP,
              event_columns=['second', 'gap', 'earlier_completed_pulses', 'input_tracks', 'complete_tracks'],
              studies=audit))
    if args.audit_only:
        return
    fits, records = {}, []
    for study, other in (('MCF10A', 'BEAS2B'), ('BEAS2B', 'MCF10A')):
        dates = sorted({e.day for e in events if e.study == study})
        for mode, held in [('within', d) for d in dates] + [('transfer', None)]:
            source = [e for e in events if e.study == (study if mode == 'within' else other) and e.day != held]
            target = [e for e in events if e.study == study and (held is None or e.day == held)]
            for parity in (0, 1):
                train = [e for e in source if e.gap % 2 != parity]; gaps = sorted({e.gap for e in train})
                candidates = [e for e in target if e.gap % 2 == parity]
                supported = {e.gap for e in candidates if any(0 < e.gap-g <= SUPPORT_RADIUS for g in gaps)
                             and any(0 < g-e.gap <= SUPPORT_RADIUS for g in gaps)}
                test = [e for e in candidates if e.gap in supported]
                if not train or not test:
                    raise ValueError(f'Unsupported predefined experiment: {study}, {mode}, {held}, {parity}')
                train, test = permute_gaps(train), permute_gaps(test)
                key = str(len(fits)); a, b = stack(train), stack(test)
                params, p, u, state_u, alg = fold_fit(a, b)
                fits[key] = dict(mode=mode, source_study=train[0].study, target_study=study, test_parity=parity,
                     train_days=sorted({e.day for e in train}), test_days=sorted({e.day for e in test}),
                     train_gaps=gaps, test_gaps=sorted(supported), train_events=len(train),
                     test_events=len(test), unmatched_gap_events=len(candidates)-len(test),
                     max_split_endpoint_difference=max(alg), parameters=params)
                score_events(test, b, p, u, state_u, mode, parity, key, records)
                print(f'{key} {mode} {study} {held or "all"} held parity {parity} train {len(train)} test {len(test)}', flush=True)
    bank = {k: np.asarray([r[k] for r in records]) for k in records[0]}
    np.savez_compressed(out/'optical_duration_events.npz', **bank, stages=np.asarray(STAGES),
                        methods=np.asarray(METHODS), flow_methods=np.asarray(FLOW_METHODS))
    save_json(out/'optical_duration_fits.json', fits)
    save_json(out/'optical_duration_scores.json', dict(script_sha256=sha(Path(__file__)), stages=STAGES, tau=[TAU_SLOW, TAU_FAST],
              ridge=RIDGE, feedback_grid=GAINS, interpolation_radius_minutes=SUPPORT_RADIUS, results=summary(bank)))
    verify(out)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--panels', type=Path); cli.add_argument('--out', type=Path, required=True)
    switch = cli.add_mutually_exclusive_group()
    switch.add_argument('--audit-only', action='store_true'); switch.add_argument('--verify-only', action='store_true')
    run(cli.parse_args())
