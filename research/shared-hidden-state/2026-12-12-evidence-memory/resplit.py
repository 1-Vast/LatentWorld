"""Six donor-block resplits on the seven original two-edge transfer studies."""
from collections import defaultdict
from dataclasses import replace
from itertools import permutations
import json
from pathlib import Path

import numpy as np
import torch

from compact import projection, ridge
from evaluate_g import seal
from family_tasks import family
from panels import Panel, components, digest, load
import pooled_eval
from score import aggregate, put, verify
from sources import EXTERNAL, GEOMETRY, INPUTS, sha, write
from trust import gains, prepare, rollout
from uncertain import initial


SALTS = ('031','137','281','419','761','997')
METHODS = ('H','H_local','H_direct','half','I','I_local','I_direct',
           'J','J_local','J_fitted_direct','J_constant')
SPACES = ('wide','latent','held')
SCOPES = ('eligible','common')
ORIGINAL = Path('arrays/transfer')
ROOT = Path('studies/resplit')
DETAIL = ROOT/'details'


def assign(panels):
    """Close donor links across all series before hashing whole blocks."""
    people = np.concatenate([p.who for p in panels])
    blocks = components(np.concatenate([p.group for p in panels]), people)
    assert all(len(set(blocks[people==d])) == 1 for d in set(people))
    result = {}
    for salt in SALTS:
        ids = sorted(set(blocks), key=lambda b:digest(f'em12/resplit/{salt}/{b}'))
        index = {v:str(i%4) for i,v in enumerate(ids)}
        folds = np.array([index[v] for v in blocks])
        result[salt] = np.split(folds, np.cumsum([len(p.who) for p in panels])[:-1])
    return result


def original(p, stem):
    tasks = list(p.tasks('transfer',2,1))
    spec = ORIGINAL/(stem+'-paired.json')
    if not tasks:
        assert not spec.exists()
        return set()
    cfgs = json.loads(spec.read_text())
    with np.load(spec.with_suffix('.npz'), allow_pickle=False) as z:
        row, task, who = z['row'], z['task'], z['unit']
    assert len(row) == sum(len(t[3]) for t in tasks)
    np.testing.assert_array_equal(p.who[row], who)
    for i,(cfg,(fold,cols,tr,te)) in enumerate(zip(cfgs,tasks,strict=True)):
        assert cfg['fold']==fold and cfg['cols']==cols.tolist() and cfg['supports']==[tr.tolist()]*2
        np.testing.assert_array_equal(row[task==i], te)
    return {int(cols[0]) for _,cols,_,_ in tasks}


def views(p, frame):
    inputs, outputs, basis = frame
    axis = {k:i for i,k in enumerate(p.genes)}
    compact = p.x[:, :, [axis[g] for g in inputs]]@basis
    held = p.x[:, :, [axis[g] for g in outputs]]
    return compact, held


def forecast(p, values, cols, tr, te, nets):
    """Build the three-stage task with the two held future rows masked."""
    ix = np.r_[tr, te]
    x = np.full((len(ix), 3, values.shape[-1]), np.nan, dtype=values.dtype)
    train, query = np.arange(len(tr)), np.arange(len(tr),len(ix))
    x[train] = values[tr][:, cols]
    x[query,0] = values[te, cols[0]]
    sub = Panel(p.name, p.genes, x, p.time[ix][:,cols], p.unit[ix], p.who[ix],
                p.group[ix], p.split[ix])
    cfg = dict(cols=[0,1,2], supports=[train.tolist()]*2)
    out, mu, _, _ = pooled_eval.predict(sub, cfg, query, nets, ablate=False)
    np.testing.assert_allclose(mu, x[train].mean(0), rtol=1e-12, atol=1e-12)
    q = x[query,0]-mu[0]
    banks, risks, direct, fit = prepare([x[train]], [p.block[tr]])
    start = initial(q)
    cut = banks[0].a.step(start, 0)
    h = banks[1].a.step(cut, 1).v
    local = banks[1].l.step(cut, 1).v
    half = banks[1].fuse(1., .5).step(banks[0].fuse(1., .5).step(start, 0), 1).v
    i = rollout(q, banks, risks)[0][-1].v
    restricted = rollout(q, banks, risks, 'local')[0][-1].v
    one = direct.fuse(*gains(fit['direct'], 'local')).step(start, 0).v
    residual = np.stack([h, local, direct.l.step(start, 0).v, half, i, restricted, one,
                         out['memory'], out['local'], out['direct'], out['constant']], 1)
    assert residual.shape == (len(te), len(METHODS), values.shape[-1]) and np.isfinite(residual).all()
    return residual, mu


def predict_series(p, compact, held, nets, path, common):
    data = defaultdict(list)
    blocks = p.block
    for j,(fold,cols,tr,te) in enumerate(p.tasks('transfer',2,1)):
        assert len(tr)>=6 and not set(blocks[tr]) & set(blocks[te])
        assert not set(p.who[tr]) & set(p.who[te])
        wide, center = forecast(p, p.x, cols, tr, te, nets)
        latent, loc = forecast(p, compact, cols, tr, te, nets)
        y = held[tr][:,cols]
        mean = y.mean(0)
        reader = ridge(compact[tr][:,cols]-loc, y-mean)
        data['wide'].append(wide+center[-1])
        data['latent'].append(latent+loc[-1])
        data['held'].append(latent@reader+mean[-1])
        data['support'].append(tr)
        data['sizes'].append(len(tr))
        data['fold'].append(int(fold))
        data['cols'].append(cols)
        data['task'].append(np.full(len(te), j))
        data['row'].append(te)
    if not data:
        return
    arrays = {k:np.asarray(v) if k in ('sizes','fold','cols') else np.concatenate(v)
              for k,v in data.items()}
    start = arrays['cols'][arrays['task'], 0]
    actual = sorted(zip(start, arrays['row']))
    expected = sorted((cols[0],r) for cols,ok in p.windows(2,1) for r in np.flatnonzero(ok))
    assert actual == expected
    np.savez(path, **arrays, split=p.split, methods=METHODS, common=np.isin(start, sorted(common)))


def generate(frame):
    coverage = []
    for name in EXTERNAL:
        panels = load(name)
        assignments = assign(panels)
        nets = pooled_eval.models(name, fresh=False)
        for series,base in enumerate(panels):
            stem = f'{name}-{series}'
            old = original(base, stem)
            compact, held = views(base, frame)
            folds = {s:replace(base, split=assignments[s][series]) for s in SALTS}
            windows = {s:{int(t[0]) for t,_ in p.windows(2,1)} for s,p in folds.items()}
            shared = old.intersection(*windows.values())
            for s,p in folds.items():
                keep = windows[s]
                path = ROOT/s/(stem+'.npz')
                predict_series(p, compact, held, nets, path, shared)
                assert path.exists() == bool(keep)
                coverage.append(dict(study=name, series=series, salt=s, original=len(old),
                                     eligible=len(keep), added=len(keep-old), lost=len(old-keep),
                                     common=len(shared)))
        print('sealed inputs replayed', name, flush=True)
    for salt in SALTS:
        seal(ROOT/salt)
        verify(ROOT/salt)
    put(Path('evidence/resplit_windows.csv'), coverage)


def score_series(path, p, targets, errors, keys, series):
    """Read sealed predictions, then join labels by row and window."""
    with np.load(path, allow_pickle=False) as z:
        row, task, cols = z['row'], z['task'], z['cols']
        np.testing.assert_array_equal(z['methods'], METHODS)
        jobs = list(replace(p, split=z['split']).tasks('transfer',2,1))
        assert len(jobs)==len(cols)
        support = np.split(z['support'], np.cumsum(z['sizes'])[:-1])
        for j,(fold,t,tr,te) in enumerate(jobs):
            assert int(fold)==z['fold'][j]
            np.testing.assert_array_equal(t, cols[j])
            np.testing.assert_array_equal(te, row[task==j])
            np.testing.assert_array_equal(tr, support[j])
        common = z['common']
        keys.extend((series, int(r), int(t)) for r,t in zip(row[common], cols[task[common],0]))
        for space,y in zip(SPACES,targets):
            target = y[row,cols[task,-1]]
            mse = np.mean((z[space]-target[:,None])**2, axis=-1)
            assert np.isfinite(mse).all() and mse.shape==(len(row),len(METHODS))
            for scope,keep in (('eligible',slice(None)), ('common',common)):
                errors[scope,space].append((p.who[row[keep]],mse[keep]))
    return len(jobs)


def scores(frame):
    bystudy, details, counts = {}, [], []
    for name in EXTERNAL:
        panels = load(name)
        targets = [(p.x, *views(p,frame)) for p in panels]
        matched = None
        for salt in SALTS:
            errors, keys, tasks = defaultdict(list), [], 0
            for j,p in enumerate(panels):
                path = ROOT/salt/f'{name}-{j}.npz'
                if path.exists():
                    tasks += score_series(path,p,targets[j],errors,keys,j)
            assert keys and len(keys)==len(set(keys))
            if matched is None:
                matched = set(keys)
            assert set(keys)==matched
            for scope in SCOPES:
                for space in SPACES:
                    who, mse = [np.concatenate(v) for v in zip(*errors[scope,space])]
                    people, grouped = aggregate(who,who,mse)
                    rmse = np.sqrt(grouped.mean(0))
                    assert (rmse>0).all() and np.isfinite(rmse).all()
                    bystudy[salt,scope,space,name] = (rmse, len(people))
                    info = dict(study=name, salt=salt, scope=scope, people=len(people), rows=len(who))
                    if space=='wide':
                        counts.append(dict(**info, eligible_tasks=tasks))
                    details.extend(dict(**info, space=space, method=m, rmse=v)
                                   for m,v in zip(METHODS,rmse))
    put(DETAIL/'study_rmse.csv', details)
    put(Path('evidence/resplit_counts.csv'), counts)
    return bystudy


def contrasts(bystudy):
    families = np.array([family(name) for name in EXTERNAL])
    assert len(set(families))==4 and len(EXTERNAL)==7
    effects, ranges = [], []
    for scope in SCOPES:
        for space in SPACES:
            for a,b in permutations(range(len(METHODS)),2):
                key = dict(scope=scope,space=space,model=METHODS[a],control=METHODS[b])
                across = []
                for salt in SALTS:
                    rmse,n = zip(*(bystudy[salt,scope,space,name] for name in EXTERNAL))
                    r = np.stack(rmse)
                    diff = 100*(1-r[:,a]/r[:,b])
                    byfamily = np.array([diff[families==f].mean() for f in np.unique(families)])
                    wins = int((byfamily>0).sum())
                    passed = byfamily.mean()>=1 and wins>=3 and diff.min()>=-2
                    across.append(dict(**key,salt=salt,people_pct=np.average(diff,weights=n),
                            study_pct=diff.mean(),family_pct=byfamily.mean(),worst_pct=diff.min(),
                            worst=EXTERNAL[diff.argmin()],study_wins=int((diff>0).sum()),
                            family_wins=wins,threshold=int(passed)))
                effects.extend(across)
                result = dict(**key,threshold_splits=sum(r['threshold'] for r in across),
                              worst=min(across,key=lambda r:r['worst_pct'])['worst'])
                for stat in ('people_pct','study_pct','family_pct','worst_pct','study_wins','family_wins'):
                    z = [r[stat] for r in across]
                    for label, op in (('min',min),('median',np.median),('max',max)):
                        result[stat+'_'+label] = op(z)
                ranges.append(result)
    for tag,rows in [('effects',effects),('ranges',ranges)]:
        put(Path(f'evidence/resplit_{tag}.csv'), [
            {k:format(v,'.10g') if isinstance(v,(float,np.floating)) else v for k,v in row.items()}
            for row in rows])


def run():
    torch.set_num_threads(1)
    verify(ORIGINAL)
    ledger = Path('evidence/inputs.sha256')
    expected = {p:h for h,p in (s.split('  ',1) for s in ledger.read_text().splitlines())}
    for p in (GEOMETRY,*INPUTS.values()):
        assert sha(p)==expected[str(p)], p
    frame = projection()
    for d in [DETAIL, *(ROOT/s for s in SALTS)]:
        d.mkdir(parents=True, exist_ok=False)
    generate(frame)
    contrasts(scores(frame))
    seal(DETAIL)
    verify(DETAIL)
    outputs = sorted(Path('evidence').glob('resplit_*.csv'))
    assert all(p.stat().st_size < 1_000_000 for p in outputs)
    write('evidence/resplit_checks.json', dict(salts=SALTS,methods=METHODS,spaces=SPACES,
          original=sha(ORIGINAL/'sealed.sha256'),inputs=sha(ledger),same_queries_common=True,
          scripts={s:sha(s) for s in ('resplit.py','pooled_eval.py','panels.py','trust.py','uncertain.py',
                                      'compact.py','score.py','evidence/resplit-plan.md')},
          families={f:sha(f'evidence/pooled_{f}.json') for f in sorted(set(map(family,EXTERNAL)))},
          sealed={d.name:sha(d/'sealed.sha256') for d in [DETAIL, *(ROOT/s for s in SALTS)]},
          summaries={p.name:sha(p) for p in outputs}))


if __name__=='__main__':
    run()
