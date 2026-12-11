"""Rescore recorded held-out predictions against the original census panels."""
import hashlib
import json
from pathlib import Path

import numpy as np

DATA = Path('/root/autodl-tmp/lcw_stage1b_routes_20261210/large/temporal/edges.npz')


def digest(file):
    h = hashlib.sha256()
    with file.open('rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''):
            h.update(chunk)
    return h.hexdigest()


def mean_by_group(errors, groups):
    return {g: float(errors[groups == g].mean()) for g in np.unique(groups)}


def trajectories(data, source, depth):
    paths = []
    indices = np.flatnonzero(data['background_id'] == source)
    for tid in np.unique(data['trajectory_id'][indices]):
        rows = indices[data['trajectory_id'][indices] == tid]
        rows = rows[np.argsort(data['step_index'][rows])]
        for i in range(len(rows) - depth + 1):
            paths.append(rows[i:i + depth])
    return np.asarray(paths)


def main():
    state, forecast = np.load('states.npz'), np.load('predictions.npz')
    scores = json.loads(Path('results.json').read_text())
    with np.load(DATA) as archive:
        data = {k: archive[k] for k in ('target_x', 'target_valid', 'target_observed', 'group_id', 'trajectory_id', 'step_index', 'source_time_hours', 'elapsed_hours', 'background_id', 'split', 'source_id', 'target_id','source_canonical_donor_id','target_canonical_donor_id')}
    split = data['split']
    allgroups = {s: set(data['group_id'][split == s]) for s in ['train', 'val', 'test']}
    assert all(allgroups[s].isdisjoint(allgroups[t]) for s,t in [('train','test'),('val','test'),('train','val')])
    assert len(set(np.r_[state['genes'],state['Agenes'],state['Bgenes']])) == 96
    summaries, checks = {}, []
    cases = {}
    for key, original in scores.items():
        source, dep, kk, panel = key.split('_')
        depth, cutoff = int(dep), int(kk[1:])
        w = trajectories(data, source, depth)
        starts = w[:,0]
        indices = np.flatnonzero(split[starts] == 'test')
        held = w[indices]
        np.testing.assert_array_equal(held,forecast[key+'_edges'])
        assert (data['target_id'][held[:,:-1]] == data['source_id'][held[:,1:]]).all()
        assert (data['group_id'][held[:,:1]] == data['group_id'][held]).all()
        group = data['group_id'][held[:,0]]
        times = np.c_[data['source_time_hours'][w[:,0]],data['source_time_hours'][w[:,cutoff]], data['source_time_hours'][w[:,-1]] + data['elapsed_hours'][w[:,-1]]]
        genes = state['Agenes' if panel == 'main32' else 'Bgenes']
        assert data['target_observed'][held[:,-1]][:,genes].all()
        y = np.stack([data['target_x'][j][data['target_valid'][j]][:,genes].mean(0) for j in held[:,-1]])
        def record(name,loss,g):
            by=mean_by_group(loss,g)
            expected=original['scores'][name]
            for gid,v in by.items():
                checks.append(abs(v-expected['by_group'][gid]))
            checks.append(abs(np.mean(list(by.values()))-expected['mse']))
        for name in ('A','B','C','D','F','D_on_F','F_on_D','D_on_ref','F_on_ref'):
            pp = forecast[key + '_' + name]
            record(name,((pp-y)**2).mean(1),group)
        pairs,matched,errors=0,[],[]
        for ix, row in enumerate(indices):
            eligible = indices[(group != group[ix]) & np.all(times[indices] == times[row],axis=1)]
            if len(eligible):
                np.testing.assert_array_equal(forecast[key + f'_partners_{ix}'],eligible)
                e = forecast[key + f'_E_{ix}']-y[ix]
                errors.append(np.mean(e**2,axis=1).mean())
                matched.append(ix)
                pairs += len(eligible)
        record('E',np.asarray(errors),group[matched])
        d = ((forecast[key+'_D'][matched]-y[matched])**2).mean(1)
        record('D_match',d,group[matched])
        assert len(matched)==original['pairs']['windows_supported'] and pairs==original['pairs']['directed']
        train = split[starts] == 'train'
        donors = set(data['source_canonical_donor_id'][held[:,0]])
        training_donors = set(data['source_canonical_donor_id'][starts[train]])
        cases[key] = dict(holdout_donors=len(donors),same_study_overlapping_training_donors=len(donors & training_donors),groups=sorted(set(group)),trajectories=len(set(data['trajectory_id'][held[:,0]])),windows=len(held),schedules=np.unique(times[indices],axis=0).tolist(),pairs=pairs,
                          train_groups=sorted(set(data['group_id'][starts][split[starts]=='train'])),val_groups=sorted(set(data['group_id'][starts][split[starts]=='val'])))
    for panel in ('main32','query32'):
        a='Cuomo_3_k1_'+panel
        b='Cuomo_3_k2_'+panel
        np.testing.assert_array_equal(forecast[a+'_edges'],forecast[b+'_edges'])
    assert max(checks) < 1e-12
    print('Verified',len(checks),'group/macro risk values, maximum absolute mismatch:',max(checks))
    Path('verification.json').write_text(json.dumps(dict(compared_scores=len(checks),max_abs_difference=max(checks),same_72h_windows=True,
        train_val_test_exclusive_by_culture=True,disjoint_gene_panels=True,files={p.name:digest(p) for p in (DATA,Path('states.npz'),Path('weights.npz'),Path('predictions.npz'),Path('results.json'))},cases=cases),indent=1))


if __name__ == '__main__':
    main()

