"""Score only sealed predictions. Keep endpoint, middle and measured refresh metrics separate."""
import argparse
import csv
from pathlib import Path
from collections import defaultdict
import numpy as np
from sources import BLOOD, sha


def put(path, rows):
    with path.open('w', newline='') as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def verify(folder):
    lines = (folder/'sealed.sha256').read_text().splitlines()
    assert lines and {x.split('  ')[1] for x in lines} == {p.name for p in folder.glob('*') if p.name!='sealed.sha256'}
    for line in lines:
        expected, name = line.split('  ')
        assert sha(folder/name) == expected, name


def center(e, task, group, source):
    out = np.full_like(e,np.nan)
    for k in np.unique(task):
        hold = task == k
        for g in (np.unique(group[hold]) if source else [None]):
            mask = hold & (group == g) if source else hold
            mask &= np.isfinite(e).all(1)
            if mask.sum() >= 2:
                out[mask] = e[mask]-e[mask].mean(0)
    return out


def error_table(z, name):
    task, unit, group = z['task'], z['unit'], z['group']
    target, mid = z['target'], z['truth_mid']
    names = [k for k in z.files if k.startswith('y_')] + ['mid', 'base_mid']
    errors, centered = [], []
    for k in names:
        err = z[k] - (target if k.startswith('y_') else mid)
        errors.append((err**2).mean(1))
        dev = center(err, task, group, name in ('Cuomo','Jerber'))
        centered.append((dev**2).mean(1))
    return (np.array([k.removeprefix('y_') for k in names]), unit, group,
            np.array(errors).T, np.array(centered).T)


def aggregate(group, unit, e):
    rows, labels = [], []
    for g in np.unique(group):
        take = group == g
        row = np.mean([e[take & (unit == u)].mean(0) for u in np.unique(unit[take])],0)
        rows.append(row)
        labels.append(g)
    return np.array(labels), np.stack(rows)


def summarize(name, variant, batches, out, paired, bygroup):
    methods = batches[0][0]
    assert all(np.array_equal(b[0], methods) for b in batches)
    unit, group, e, dev = [np.concatenate([b[j] for b in batches]) for j in range(1,5)]
    def score(column):
        return np.sqrt(aggregate(group, unit, column)[1].mean(0))
    scores = score(e)
    for j, method in enumerate(methods):
        v = np.isfinite(dev[:,j])
        scaled = np.sqrt(aggregate(group[v], unit[v], dev[v,j])[1].mean()) if v.any() else ''
        finite = np.isfinite(e[:,j])
        raw = scores[j]
        if not finite.all():
            raw = np.sqrt(aggregate(group[finite], unit[finite], e[finite,j])[1].mean()) if finite.any() else ''
        out.append(dict(study=name, condition=variant, method=method, n_people=len(set(unit[finite])),
                   n_rows=finite.sum(), rmse=raw, centered=scaled))
    ids, raw = aggregate(group, unit, e)
    for g, row in zip(ids, raw):
        for k, v in zip(methods, row):
            if np.isfinite(v):
                bygroup.append(dict(study=name, condition=variant, group=g, method=k, mse=v))
    for j, method in enumerate(methods):
        target = ('mid' if method in ('mid','base_mid') else
                  'refresh' if method in ('pooled_cut','direct_cut','reset','refresh','swap_history') else 'memory')
        a = int(np.flatnonzero(methods == target)[0])
        take = np.isfinite(e[:,[j,a]]).all(1)
        if not take.any():
            continue
        labels, pair = aggregate(group[take], unit[take], e[take][:,[j,a]])
        sample = np.random.default_rng(187).integers(len(labels),size=(5000,len(labels)))
        boot = pair[sample].mean(1)
        lo, hi = np.quantile(100*(1-np.sqrt(boot[:,1]/boot[:,0])), [.025,.975])
        point = 100*(1-np.sqrt(pair[:,1].mean()/pair[:,0].mean()))
        paired.append(dict(study=name, condition=variant, model=target, control=method,
                           rows=take.sum(), units=len(labels), wins=int((pair[:,0]>pair[:,1]).sum()),
                           improvement_pct=point, lower_pct=lo, upper_pct=hi))


def main(folder, tag):
    verify(folder)
    groups, out, paired, detailed = defaultdict(list), [], [], []
    for path in sorted(folder.glob('*.npz')):
        name, series, variant = path.stem.split('-')
        with np.load(path, allow_pickle=False) as z:
            groups[name,variant].append(error_table(z,name))
    for (name, variant), batches in groups.items():
        summarize(name,variant,batches,out,paired,detailed)
    put(Path('evidence')/(tag+'.csv'),out)
    put(Path('evidence')/(tag+'_paired.csv'),paired)
    put(folder.parent/(tag+'_group.csv'),detailed)
    if any(k[0] in BLOOD for k in groups):
        summary = []
        for variant, method in sorted({(r['condition'],r['control']) for r in paired}):
            a = [r for r in paired if r['condition']==variant and r['control']==method]
            fam = defaultdict(list)
            for r in a:
                fam['blood' if r['study'] in BLOOD else r['study']].append(r['improvement_pct'])
            v = [np.mean(q) for q in fam.values()]
            w = [r['improvement_pct'] for r in a]
            summary.append(dict(condition=variant, model=a[0]['model'], control=method,
               studies=len(a), study_wins=sum(t>0 for t in w), macro_pct=np.mean(w),
               families=len(v), family_wins=sum(t>0 for t in v), family_pct=np.mean(v), worst_pct=min(w)))
        put(Path('evidence')/(tag+'_summary.csv'),summary)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('tag')
    args=p.parse_args()
    main(args.folder, args.tag)
