"""Fold-isolated, two-horizon open-loop tests on independent public studies."""
import csv
import gzip
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.distance import cdist


CATALOG = Path('/root/autodl-tmp/lcw_corpora_20261204/catalog/genes.tsv')
MODES = ['local25', 'local75', 'pooled', 'persistence', 'common', 'linear.02', 'linear.5', 'rbf.02', 'rbf.5']


def activation_counts():
    ns = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
    with zipfile.ZipFile('activation.xlsx') as book:
        assert book.testzip() is None
        ss = [''.join(n.itertext()) for n in ET.fromstring(book.read('xl/sharedStrings.xml'))]
        with book.open('xl/worksheets/sheet6.xml') as sheet:
            for _, row in ET.iterparse(sheet):
                if row.tag != ns + 'row':
                    continue
                columns = {}
                for cell in row:
                    v = cell.find(ns + 'v')
                    if v is not None:
                        value = ss[int(v.text)] if cell.get('t') == 's' else v.text
                        columns[re.match(r'[A-Z]+', cell.get('r'))[0]] = value
                number = int(row.get('r'))
                if number == 2:
                    sample_cols = [k for k, v in columns.items() if v.startswith('Rep')]
                    yield '', [columns[k] for k in sample_cols]
                elif number >= 3 and columns.get('A', '').startswith('ENSG'):
                    yield columns['A'], [float(columns[k]) for k in sample_cols]
                row.clear()


def prepare(name):
    with CATALOG.open() as f:
        panel = [r['gene_id'] for r in csv.DictReader(f, delimiter='\t')]
    panel_set = set(panel)
    if name == 'heart':
        src = gzip.open('heart.counts.gz', 'rt')
        rows = csv.reader(src, delimiter='\t')
        rows = ((r[0], r[1:]) for r in rows)
    else:
        rows = activation_counts()
    _, labels = next(rows)
    depth = np.zeros(len(labels))
    table = {}
    for gene, row in rows:
        values = np.asarray(row, float)
        depth += values
        if gene in panel_set:
            assert gene not in table
            table[gene] = values
    genes = [g for g in panel if g in table]
    norm = np.log1p(1e4 * np.stack([table[g] for g in genes]).T / depth[:, None])
    samples = []
    if name == 'heart':
        for i, label in enumerate(labels):
            match = re.fullmatch(r'H([0-9]+)R?_([ABCD])', label)
            if match:
                samples.append((match[1], 'iPSC-CM', dict(A=0, B=6, C=12, D=30)[match[2]], i))
    else:
        for i, label in enumerate(labels):
            match = re.fullmatch(r'Rep([0-9]+)(CD[48])([0-9]+)(h|d)(?:_dup)?', label)
            assert match
            samples.append((match[1], match[2], int(match[3]) * (24 if match[4] == 'd' else 1), i))
    donors, states, times = [sorted(set(s[j] for s in samples)) for j in range(3)]
    data = np.stack([np.stack([np.stack([norm[[i for a, b, c, i in samples if (a, b, c) == (who, sub, hour)]].mean(0)
                                        for hour in times]) for sub in states]) for who in donors])
    assert np.isfinite(data).all()
    np.savez_compressed(name+'-source.npz', genes=genes, x=data, donors=donors, types=states, hours=times,
                        measured_samples=len(samples), total_samples=len(labels))


def apply(x, y, z, mode):
    mx, my = x.mean(0), y.mean(0)
    xx, yy, zz = x-mx, y-my, z-mx
    if mode == 'persistence':
        return my + zz
    if mode == 'common':
        return np.broadcast_to(my, (len(z), len(my)))
    if mode.startswith('local') or mode == 'pooled':
        var = np.mean(xx**2, 0)
        cov = np.mean(xx*yy, 0)
        ratio = cov.sum() / max(var.sum(), 1e-12)
        # The global slope supplies a declared cross-gene shrinkage target.
        weight = {'pooled': 0, 'local25': .25, 'local75': .75}[mode]
        local = (cov + .001*ratio) / (var+.001)
        return my + zz*((1-weight)*ratio + weight*local)
    kind, lam = mode.split('.')
    scale = np.maximum(.05, x.std(0))
    xx, zz = xx/scale, zz/scale
    def gram(q):
        if kind == 'linear':
            return q@xx.T / xx.shape[1]
        return np.exp(-cdist(q, xx, 'sqeuclidean')/(2*xx.shape[1]))
    k = gram(xx)
    kc = k-k.mean(0)-k.mean(1)[:,None]+k.mean()
    p = gram(zz)
    return my + (p-k.mean(0)-p.mean(1)[:,None]+k.mean()) @ np.linalg.solve(kc+float('.'+lam)*np.eye(len(k)), yy)


def models(x, tr, te, mid=None):
    a,b,c = x[tr].transpose(1,0,2)
    q = x[te,0]
    d, s, skip = [], [], []
    for m in MODES:
        d.append(apply(a,c,q,m))
        p = apply(a,b,q,m) if mid is None else mid
        s.append(apply(b,c,p,m))
        skip.append(apply(b,c,b.mean(0)+q-a.mean(0),m))
    return [np.stack(v, 1) for v in (d,s,skip)]


def reliability(x):
    def corr(a,b):
        a,b = a-a.mean(0), b-b.mean(0)
        return (a*b).sum(0)/np.sqrt((a*a).sum(0)*(b*b).sum(0)+1e-12)
    return corr(x[:,0], x[:,1])*corr(x[:,1],x[:,2])


def bins(x):
    return np.searchsorted(np.quantile(x, [1/3, 2/3]), x, side='left')


def optimum(d, direction, y, use):
    v = direction[use]
    return float(np.clip(((y-d)[use]*v).sum()/max(1e-12, (v*v).sum()), 0, 1))


def fit_window(x, i):
    others = np.flatnonzero(np.arange(len(x)) != i)
    fold_direct, fold_two, fold_group = [], [], []
    for j in others:
        tr = others[others!=j]
        d, s, _ = models(x, tr, [j])
        fold_direct.append(d[0])
        fold_two.append(s[0])
        fold_group.append(bins(reliability(x[tr])))
    y = x[others,2]
    ds, ss = np.stack(fold_direct), np.stack(fold_two)
    d_idx = int(np.argmin(((ds-y[:,None])**2).mean((0,2))))
    s_idx = int(np.argmin(((ss-y[:,None])**2).mean((0,2))))
    od, os = ds[:,d_idx], ss[:,s_idx]
    diff, grouped = os-od, np.stack(fold_group)
    agg = optimum(od,diff,y,np.ones_like(diff,bool))
    weights = [(.5*agg+.5*optimum(od,diff,y,grouped==k)) if np.any(grouped==k) else agg for k in range(3)]
    category = bins(reliability(x[others]))
    w = np.asarray(weights)[category]
    d, s, sk = models(x,others,[i])
    d, s, sk = d[0,d_idx], s[0,s_idx], sk[0,s_idx]
    dd = s-d
    alt = np.random.default_rng(973).permutation(w)
    first = apply(x[others,0], x[others,1], x[[i],0], MODES[s_idx])
    m = x[others,1].mean(0) + x[[i],0] - x[others,0].mean(0)
    foreign = apply(x[others,0], x[others,1], x[others,0], MODES[s_idx])
    mid = m+foreign-(x[others,1].mean(0)+x[others,0]-x[others,0].mean(0))
    sw = apply(x[others,1], x[others,2], mid, MODES[s_idx])
    truth = apply(x[others,1], x[others,2], x[[i],1], MODES[s_idx])[0]
    pred = dict(direct=d, two=s, skip=sk, gated=d+w*dd, uniform=d+agg*dd, permuted=d+alt*dd,
                hard=s if ((os-y)**2).sum()<((od-y)**2).sum() else d,
                gate_skip=d+w*(sk-d), measured=truth, common=x[others,2].mean(0))
    notes = dict(direct=MODES[d_idx],two=MODES[s_idx],uniform_weight=agg,weights=weights,
                 donors_for_calibration=len(others))
    return pred, d+w*(sw-d), notes


def freeze(name):
    data = np.load(name+'-source.npz')
    x = data['x']
    out, choices = {}, {}
    for kind, label in enumerate(data['types']):
        for start in range(x.shape[2]-2):
            key = str(label)+'-'+str(start)
            frozen, swapped, details = [], [], []
            for i in range(len(x)):
                p, sw, dt = fit_window(x[:,kind,start:start+3], i)
                frozen.append(p)
                swapped.append(sw)
                details.append(dt)
            for method in frozen[0]:
                out[key+'/'+method] = np.stack([p[method] for p in frozen])
            out[key+'/wrong_deviation'] = np.stack(swapped)
            choices[key]=details
    f=Path(name+'-forecast.npz')
    np.savez_compressed(f,**out)
    Path(name+'-forecast.sha256').write_text(hashlib.sha256(f.read_bytes()).hexdigest())
    Path(name+'-choices.json').write_text(json.dumps(choices,indent=2))


def score(name):
    data, preds = np.load(name+'-source.npz'), np.load(name+'-forecast.npz')
    details = json.loads(Path(name+'-choices.json').read_text())
    errors = {}
    for i,label in enumerate(data['types']):
        for j in range(len(data['hours'])-2):
            prefix = str(label)+'-'+str(j)+'/'
            y = data['x'][:,i,j+2]
            for k in preds.files:
                if k.startswith(prefix):
                    v=preds[k]
                    loss=((v-y[:,None] if v.ndim==3 else v-y)**2).reshape(len(y),-1).mean(1)
                    errors.setdefault(k[len(prefix):],[]).append(loss)
    losses={k:np.stack(v).mean(0) for k,v in errors.items()}
    result=dict(genes=len(data['genes']),donors=list(data['donors']),type_labels=list(data['types']),
                times=list(map(int,data['hours'])),measured_samples=int(data['measured_samples']),
                rmse={k:float(np.sqrt(v.mean())) for k,v in losses.items()},
                rmse_by_donor={k:np.sqrt(v).tolist() for k,v in losses.items()},
                gate_wins_vs_direct=int(np.sum(losses['gated']<losses['direct'])),
                gate_wins_vs_uniform=int(np.sum(losses['gated']<losses['uniform'])),
                gate_changed=sum(any(max(n['weights'])>0 for n in v) for v in details.values()))
    Path(name+'-external.json').write_text(json.dumps(result,indent=2))
    print(name,result['rmse'],flush=True)


if __name__=='__main__':
    operation,study=sys.argv[1:3]
    {'prepare':prepare,'freeze':freeze,'score':score}[operation](study)
