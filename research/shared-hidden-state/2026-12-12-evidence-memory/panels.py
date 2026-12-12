"""Identity groups, known schedules and folds. Build windows without using expression ranks."""
from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np

from sources import BLOOD, TRAIN, EXTERNAL, INPUTS, sha, write


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def components(pool, donor):
    """Transitive closure over pool-donor incidence, including repeated trajectories."""
    lab = np.array(pool, dtype='<U96')
    for _ in range(len(set(pool)) + 1):
        prev = lab.copy()
        for d in np.unique(donor):
            m = np.unique(lab[donor == d])
            if len(m) > 1:
                lab[np.isin(lab, m)] = m[0]
        if np.array_equal(lab, prev):
            return lab
    raise ValueError('pool graph did not close')


@dataclass
class Panel:
    name: str
    genes: np.ndarray
    x: np.ndarray
    time: np.ndarray
    unit: np.ndarray
    who: np.ndarray
    group: np.ndarray
    split: np.ndarray

    @property
    def block(self):
        return components(self.group, self.who)

    @property
    def observed(self):
        return np.isfinite(self.time)

    def folds(self, mode):
        if self.name in TRAIN:
            assert mode in ('val', 'test')
            yield 'official', self.split == 'train', self.split == mode
        else:
            assert mode == 'transfer'
            for j in range(4):
                held = self.split == str(j)
                yield str(j), ~held, held

    def windows(self, steps, stride=1):
        for i in range(self.x.shape[1] - stride * steps):
            cols = np.arange(i, i + stride * steps + 1, stride)
            observed = self.observed[:, cols].all(1)
            if self.name not in TRAIN:
                if min((tr & observed).sum() for _, tr, _ in self.folds('transfer')) < 6:
                    continue
            yield cols, observed

    def tasks(self, mode, steps=2, stride=1):
        for fold, fit, held in self.folds(mode):
            for cols, valid in self.windows(steps, stride):
                train, test = np.flatnonzero(fit & valid), np.flatnonzero(held & valid)
                if len(test) and len(train) >= 6:
                    yield fold, cols, train, test


def source(name, f):
    meta = f['meta']
    t = meta[:, 1].astype(int)
    units, days = np.unique(meta[:, 0]), np.unique(t)
    mat = np.full((len(units), len(days)), -1)
    for i, (h, d) in enumerate(zip(meta[:, 0], t)):
        row, col = np.searchsorted(units, h), np.searchsorted(days, d)
        assert mat[row, col] < 0
        mat[row, col] = i
    m = mat >= 0
    time = np.where(m, days, np.nan)
    x = f['mean'][mat, :, 0]
    x[~m] = np.nan
    labels = meta[mat.max(1)]
    for j in (2, 3, 4):
        assert (meta[mat, j][m] == np.broadcast_to(labels[:, j, None], m.shape)[m]).all()
    return Panel(name, f['genes'], x, time, units, labels[:, 3], labels[:, 2], labels[:, 4])


def blood(name, f):
    unit = np.char.add(np.char.add(f['donor'], '/'), f['segment'])
    units, first = np.unique(unit, return_index=True)
    dt = dict(GSE56931=4, GSE48113=4, GSE39445=3, GSE113883=2)[name]
    t = f['hours']
    idx = []
    for u in units:
        rows = np.flatnonzero(unit == u)
        origin = dict(GSE56931=32, GSE113883=1).get(name, t[rows].min())
        ticks = (t[rows] - origin) / dt
        keep = np.abs(ticks - ticks.round()) <= .4
        slots = ticks[keep].round().astype(int)
        assert len(set(slots)) == len(slots) and min(slots) >= 0
        idx.append((rows[keep], slots))
    m = max(q.max() for _, q in idx) + 1
    time = np.full((len(idx), m), np.nan)
    x = np.full((*time.shape, len(f['genes'])), np.nan)
    data = f['x']
    for i, (rows, slots) in enumerate(idx):
        time[i, slots] = t[rows]
        x[i, slots] = data[rows]
    return units, f['donor'][first], x, time


def load(name):
    with np.load(INPUTS[name], allow_pickle=False) as f:
        if name in TRAIN:
            return [source(name, f)]
        if name in BLOOD:
            units, donors, x, times = blood(name, f)
        elif name == 'Hypoxia':
            units = donors = f['donors']
            x = f['x'][:, 0]
            times = np.broadcast_to(f['hours'], x.shape[:2]).astype(float)
        else:
            m = f['roles'] == 'A'
            units, donors, x = f['ids'][m], f['don'][m], f['data'][m]
            times = np.broadcast_to(f['times'], x.shape[:2]).astype(float)
            times[~np.isfinite(x).all(2)] = np.nan
        people = sorted(set(donors), key=lambda s: digest('em12/' + s))
        split = np.array([str(people.index(s) % 4) for s in donors])
        p = Panel(name, f['genes'], x, times, units, donors, donors, split)
        if name not in BLOOD:
            return [p]
        condition = np.array([u.split('/', 1)[1] for u in units])
        return [Panel(name, p.genes, x[k], times[k], units[k], donors[k], donors[k], split[k])
                for s in np.unique(condition) for k in [condition == s]]


def split_support(p, train, flip=False):
    block = p.block
    ids = sorted(set(block[train]), key=lambda s: digest('em12/disjoint/' + s))
    a, b = [], []
    for s in ids:
        group = train[block[train] == s]
        (a if len(a) <= len(b) else b).extend(group)
    a, b = np.array(a, int), np.array(b, int)
    assert not set(p.who[a]) & set(p.who[b]) and not set(block[a]) & set(block[b])
    return (b, a) if flip else (a, b)


def audit():
    a, b = (load(name)[0] for name in TRAIN)
    byid = np.r_[a.who, b.who]
    labels = np.r_[a.split, b.split]
    links = components(np.r_[a.group, b.group], byid)
    checks = {}
    for role in np.unique(labels):
        keep = labels == role
        assert not set(links[keep]) & set(links[~keep])
        checks[role] = dict(donors=len(set(byid[keep])), blocks=len(set(links[keep])))
    membership, counts = {}, {}
    for name in TRAIN + EXTERNAL:
        for series, p in enumerate(load(name)):
            key = name + '/' + str(series)
            assert np.isfinite(p.x[p.observed]).all()
            assert ((np.diff(p.time, axis=1) > 0) | ~np.isfinite(np.diff(p.time, axis=1))).all()
            membership[key] = [[digest(u), digest(w), digest(g), digest(b), role,
                                [int(j) for j in np.flatnonzero(ok)]]
                               for u, w, g, b, role, ok in zip(p.unit, p.who, p.group, p.block,
                                                              p.split, p.observed)]
            for mode in (('val', 'test') if name in TRAIN else ('transfer',)):
                for steps, stride in ((2, 1), (3, 1), (4, 1), (6, 1), (2, 2)):
                    q, sizes, disjoint = [], [], []
                    for fold, cols, tr, te in p.tasks(mode, steps, stride):
                        assert not set(p.block[tr]) & set(p.block[te])
                        assert not set(p.who[tr]) & set(p.who[te])
                        q.extend(p.who[te])
                        sizes.append(len(tr))
                        if steps == 2:
                            pair = split_support(p, tr)
                            disjoint.extend(map(len, pair))
                    if sizes:
                        counts[f'{key}/{mode}/{steps}x{stride}'] = dict(windows=len(q),
                            units=len(set(q)), min_train=min(sizes),
                            smaller_edge=min(disjoint) if disjoint else None)
            print(key, p.x.shape, p.observed.sum(), 'visits', len(set(p.who)), 'donors', flush=True)
    write('evidence/membership.json', membership)
    write('evidence/coverage.json', counts)
    write('evidence/checks.json', dict(linked=checks, membership=sha(Path('evidence/membership.json')),
          coverage=sha(Path('evidence/coverage.json')), version=sha(Path('panels.py'))))


if __name__ == '__main__':
    audit()
