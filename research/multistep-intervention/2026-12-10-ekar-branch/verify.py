"""Audit the two-dose experiment from panel observations and primary weights only."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


MARKERS = ['EGR1_nuc', 'PERK_nuc', 'cJun_nuc', 'cMyc_nuc', 'pcFos_nuc',
           'cFos_nuc', 'pRB_nuc', 'FRA1_nuc']
METHODS = ['open', 'swap', 'skip', 'restart', 'direct', 'restart_direct',
           'common', 'common_abs', 'carry']
ARMS = ('continue', 'inhibit')


def read(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def shape(z):
    return np.column_stack([z[:, 0], z[:, 0] - z[:, 1], z[:, 1] - z[:, 2]])


def design(z, a):
    s = shape(z)
    return np.column_stack((s, a, s * a[:, None]))


def inputs(z, a, t, f):
    arm = a if t >= f['cut'] else np.zeros_like(a)
    phase = (t - f['event']) / (f['horizon'] + 1 - f['event'])
    elapsed = max(0, t - f['cut']) / (f['horizon'] + 1 - f['cut'])
    return np.column_stack((design(z, arm), np.full(len(z), phase), np.full(len(z), phase**2), arm * elapsed))


def predict(w, k, x):
    return ((x - w[k + '_mean']) / w[k + '_scale']) @ w[k + '_coef'] + w[k + '_bias']


def roll(w, k, z, a, steps, frames):
    path = []
    for t in steps:
        new = z[:, :1] + predict(w, k + '_step', inputs(z, a, t, frames))
        z = np.column_stack((new, z[:, 0], z[:, 1]))
        path.append(new)
    return np.column_stack(path), z


def groups(*fields):
    matrix = np.column_stack(fields)
    for group in np.unique(matrix, axis=0):
        yield tuple(group), np.flatnonzero((matrix == group).all(1))


def case_weights(date, plate, well):
    w = np.zeros(len(well))
    for (d, p, _), ix in groups(date, plate, well):
        nplates = len(np.unique(plate[date == d]))
        nwells = len(np.unique(well[(date == d) & (plate == p)]))
        w[ix] = 1 / (len(np.unique(date)) * nplates * nwells * len(ix))
    return w


def normal_equations(w, key, x, y, weights, penalty, check):
    """Test whether the supplied ridge solution satisfies the train-only objective."""
    weights = weights / weights.sum()
    m = np.average(x, weights=weights, axis=0)
    s = np.sqrt(np.average((x - m)**2, axis=0, weights=weights))
    s[s < 1e-8] = 1
    b = np.average(y, axis=0, weights=weights)
    check('train_mean', m, w[key + '_mean'])
    check('train_scale', s, w[key + '_scale'])
    check('train_bias', b, w[key + '_bias'])
    z = (x - m) / s
    coef = w[key + '_coef']
    residual = z @ coef + b - y
    score = z.T @ (weights[:, None] * residual) + penalty * coef
    check('train_stationarity', score, np.zeros_like(score))


def verify_one(panel_path, output, weights, source_folds=None):
    panel = read(panel_path)
    result = json.loads((output / 'summary.json').read_text(encoding='utf8'))
    f = result['frames']
    pred = read(output / 'predictions.npz')
    assert panel['protein_names'].tolist() == pred['protein_names'].tolist() == result['protein_names'] == MARKERS
    assert result['fit_mode'] == ('date_holdout' if source_folds is None else 'frozen_date_matched_transfer')
    maxima, counts = {}, {}

    def check(key, actual, expected):
        a, b = np.array(actual, dtype=float), np.array(expected, dtype=float)
        assert a.shape == b.shape, (key, a.shape, b.shape)
        np.testing.assert_allclose(a, b, atol=2e-8, rtol=2e-9, equal_nan=True, err_msg=key)
        ok = np.isfinite(a)
        if ok.any():
            maxima[key] = max(maxima.get(key, 0.), float(np.max(np.abs(a[ok] - b[ok]))))
        counts[key] = counts.get(key, 0) + a.size

    raw = panel['y']
    stride, start, cut, final = [f[k] for k in ('stride', 'start', 'cut', 'horizon')]
    full = raw[:, start - 3*stride:final + 1].reshape(len(raw), -1, stride)
    blocks = np.mean(full, axis=2, dtype=np.float64)
    split = (cut - start) // stride
    times = np.arange(start, final + 1, stride)
    states = np.stack((blocks[:, 2:], blocks[:, 1:-1], blocks[:, :-2]), axis=2)
    history = states[:, 0]
    mid = states[:, split]
    future = states[:, split+1:, 0]
    plate, well, arms = (panel[k].astype(str) for k in ('plate', 'well', 'arm'))
    dates = panel.get('date', plate).astype(str)
    a = (arms == 'inhibit').astype(float)
    keep = np.isin(arms, ARMS) & np.isfinite(blocks).all(1)
    available = np.flatnonzero(keep)
    row = pred['source_index']
    assert np.issubdtype(row.dtype, np.integer) and len(row) == len(np.unique(row))
    for key, field in [('date', dates), ('well', well), ('plate', plate), ('arm', arms)]:
        np.testing.assert_array_equal(pred[key], field[row])
    check('history', pred['start_state'], history[row])
    check('measured_mid', pred['observed_mid'], mid[row])
    check('prefix_truth', pred['truth_prefix'], blocks[row, 3:3 + split])
    check('future', pred['truth'], future[row])
    check('protein_truth', pred['protein_truth'], panel['proteins'][row])
    by_fold = {z['date']: z for z in result['folds']}
    assert set(by_fold) == set(dates[available])
    day_names = sorted(by_fold)
    expected_rows = []
    for day_id, day in enumerate(day_names):
        rec = by_fold[day]
        training = available[dates[available] != day]
        expected_arms = sorted(set(arms[training])) if source_folds is None else source_folds[day]['train_arms']
        key = f'f{day_id}' if source_folds is None else source_folds[day]['weight_prefix']
        assert rec['train_arms'] == expected_arms and rec['weight_prefix'] == key
        assert rec['scored'] == (len(expected_arms) == 2)
        if not rec['scored']:
            continue
        expected_index = available[dates[available] == day]
        expected_rows.extend(expected_index)
        ii = np.where(dates[row] == day)[0]
        ix = row[ii]
        np.testing.assert_array_equal(ix, expected_index)
        if source_folds is None:
            assert not set(ix).intersection(training)
            case = case_weights(dates[training], plate[training], well[training])
            xx = np.concatenate([inputs(states[training, j], a[training], t, f) for j,t in enumerate(times)])
            yy = np.concatenate([np.diff(states[training, j:j+2, 0], axis=1) for j in range(len(times))])
            normal_equations(weights, key + '_step', xx, yy, np.tile(case,len(times)), result['ridge'], check)
            for name, state in [('direct', history), ('restart_direct', mid)]:
                normal_equations(weights, key + '_' + name, design(state[training],a[training]),
                                 future[training]-state[training,:1], case, result['ridge'], check)
        src = history[ix]
        prefix, generated = roll(weights,key,src,np.zeros(len(ix)),times[:split],f)
        prefix_other, mid_other = roll(weights,key,src,np.ones(len(ix)),times[:split],f)
        np.testing.assert_array_equal(prefix, prefix_other)
        np.testing.assert_array_equal(generated, mid_other)
        check('predicted_prefix', pred['prefix'][ii], prefix)
        check('predicted_mid', pred['predicted_mid'][ii], generated)
        swap = np.full_like(generated,np.nan)
        for _, unit in groups(plate[ix], well[ix]):
            donors = pred['swap_donor_source_index'][ii[unit]]
            assert np.unique(arms[ix[unit]]).size == 1
            if len(unit) == 1:
                assert donors[0] == -1
                continue
            prev = unit[np.arange(len(unit))-1]
            np.testing.assert_array_equal(donors,ix[prev])
            assert np.all(donors != ix[unit])
            swap[unit] = src[unit] + (generated[prev] - src[prev])
        check('swapped_mid', pred['swapped_mid'][ii], swap)
        terminal = {'observed_terminal': states[ix,-1,:]}
        for name, z in [('open', generated), ('swap',swap), ('skip',src), ('restart',mid[ix])]:
            path, terminal[name] = roll(weights,key,z,a[ix],times[split:],f)
            check(name, pred[name][ii], path)
        for idx, arm in enumerate(ARMS):
            units = np.full(len(ix),float(idx))
            path, _ = roll(weights,key,generated,units,times[split:],f)
            check('queried_open', pred['open_if_' + arm][ii], path)
            direct = src[:,:1] + predict(weights,key + '_direct',design(src,units))
            check('queried_direct', pred['direct_if_' + arm][ii], direct)
            cells = ii[a[ix] == idx]
            raw_rows = row[cells]
            check('common', pred['common'][cells], history[raw_rows,:1] + weights[f'{key}_common_delta_{idx}'])
            check('common_abs', pred['common_abs'][cells], np.tile(weights[f'{key}_common_abs_{idx}'],(len(cells),1)))
        check('carry', pred['carry'][ii], np.broadcast_to(src[:,:1],future[ix].shape))
        for name, z in [('direct',src),('restart_direct',mid[ix])]:
            check(name, pred[name][ii], z[:,:1]+predict(weights,key+'_'+name,design(z,a[ix])))
        for col in range(8):
            obs = f'{key}_protein_{col}_obs'
            direct = f'{key}_protein_{col}_direct'
            if source_folds is None:
                tr = training[np.isfinite(panel['proteins'][training,col])]
                wt = case_weights(dates[tr], plate[tr], well[tr])
                y = panel['proteins'][tr,col:col+1]
                normal_equations(weights,obs,shape(states[tr,-1]),y,wt,result['ridge'],check)
                normal_equations(weights,direct,design(history[tr],a[tr]),y,wt,result['ridge'],check)
            for name,z in terminal.items():
                check('protein_' + name, pred['protein_' + name][ii,col],predict(weights,obs,shape(z))[:,0])
            check('protein_direct', pred['protein_direct'][ii,col],predict(weights,direct,design(src,a[ix]))[:,0])
        check('protein_scale', pred['protein_scale'][ii], np.tile(weights[key+'_protein_scale'],(len(ix),1)))
    np.testing.assert_array_equal(row,np.array(expected_rows))
    facts = {(z['date'],z['plate'],z['well'],z['arm']):z for z in result['units']}
    assert len(facts) == len(list(groups(dates[row],plate[row],well[row],arms[row])))
    for unit, ii in groups(dates[row], plate[row], well[row], arms[row]):
        rec = facts[unit]
        assert rec['cells'] == len(ii)
        for name in METHODS:
            values = np.mean((pred[name][ii]-future[row[ii]])**2,axis=0)
            if not np.isfinite(values).all():
                assert name not in rec['scores']
                continue
            saved = rec['scores'][name]
            check('well_curve', values, saved['trajectory_mse'])
            check('well_score', [values.mean(),values[-1]], [saved['mse'],saved['final_mse']])
        for name in ('open','direct','swap','skip','restart','observed_terminal'):
            err = (pred['protein_'+name][ii]-panel['proteins'][row[ii]]) / pred['protein_scale'][ii]
            stat = rec['protein_standardized_mse']
            check('well_marker_n', np.isfinite(err).sum(0),stat[name+'_n'])
            check('well_marker_mse', np.nanmean(err**2,axis=0),stat[name])
    observed_days = result['branch_contrast']['by_date']
    for arm, arm_summary in result['arm_macro'].items():
        assert arm in ARMS
        accum = {name: [] for name in METHODS}
        for day, saved in arm_summary['by_date'].items():
            selected = [r for (d,_,_,a0),r in facts.items() if d == day and a0 == arm]
            plates = sorted({r['plate'] for r in selected})
            for name in METHODS:
                if not all(name in r['scores'] for r in selected):
                    assert name not in saved
                    continue
                per_plate = [np.mean([[r['scores'][name]['mse'],r['scores'][name]['final_mse']]
                                      for r in selected if r['plate'] == p],axis=0) for p in plates]
                v = np.mean(per_plate,axis=0)
                check('day_arm_mse', v, saved[name])
                accum[name].append(v)
        for name, values in accum.items():
            if len(values) == len(arm_summary['by_date']):
                check('date_balanced_arm_mse', np.mean(values,axis=0), arm_summary['means'][name])
    rmse = {name:[] for name in ('open','direct')}
    for day,saved in observed_days.items():
        pools = {}
        for arm in ARMS:
            idx = np.flatnonzero((dates[row] == day) & (arms[row] == arm))
            wells = list(groups(plate[row[idx]],well[row[idx]]))
            assert len(wells) == saved['wells'][arm]
            def avg(v):
                return np.stack([np.mean(v[idx[q]],axis=0) for _,q in wells]).mean(0)
            pools[arm] = {'truth':avg(future[row]),'history':avg(history[row])}
            for name in rmse:
                pools[arm][name] = avg(pred[name+'_if_inhibit']-pred[name+'_if_continue'])
        diff = pools['inhibit']['truth']-pools['continue']['truth']
        check('observed_branch',diff,saved['observed_difference'])
        check('observed_history',pools['inhibit']['history']-pools['continue']['history'],saved['source_difference_latest_first'])
        for name in rmse:
            contrast = (pools['inhibit'][name] + pools['continue'][name])/2
            check('branch_prediction',contrast,saved[name]['predicted_difference'])
            rmse[name].append(float(np.sqrt(np.mean((diff-contrast)**2))))
            check('branch_rmse',rmse[name][-1],saved[name]['rmse'])
    assert set(observed_days) == {d for d in dates[row] if set(arms[row][dates[row] == d]) == set(ARMS)}
    for name,v in rmse.items():
        check('branch_macro',np.mean(v),result['branch_contrast']['mean_date_rmse'][name])
    return dict(tracks=len(row), dates=day_names, markers=MARKERS, wells=len(facts), max_abs_error=maxima,
                numerical_checks=counts, branch_rmse_by_date=rmse,
                sha256={p.name:digest(p) for p in (panel_path,output/'summary.json',output/'predictions.npz')}), by_fold


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--panel',required=True,type=Path)
    parser.add_argument('--transfer',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args = parser.parse_args()
    w = args.out/'weights.npz'
    assert not (args.out/'transfer'/'weights.npz').exists()
    if 'source_row' in (primary_panel := read(args.panel)) and 'source_row' in (transfer_panel := read(args.transfer)):
        assert set(primary_panel['source_row']).isdisjoint(transfer_panel['source_row'])
    params = read(w)
    primary, folds = verify_one(args.panel,args.out,params)
    transfer, _ = verify_one(args.transfer,args.out/'transfer',params,folds)
    receipt = dict(primary=primary,transfer=transfer,primary_weights_sha256=digest(w))
    (args.out/'verification.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf8')
    print('Verified primary/transfer tracks:',primary['tracks'],transfer['tracks'])
