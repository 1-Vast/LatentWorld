"""Locked evaluation on LARRY, lung drug menus, frozen encoder and CRC dose branches."""
import argparse
from collections import defaultdict
import hashlib
import itertools
import json
import os
import pickle
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path('/root/autodl-tmp/lcw_midstate150_20261203')
CORE = Path('/root/autodl-tmp/lcw_midstate150_core_20261203')
sys.path.insert(0, str(CORE))
from run import clone, stratify
from adapter import valid
from verify import menu
from residual import PartialReadout, grid

os.chdir(CORE)
OUT = HERE / 'predictions'; OUT.mkdir(exist_ok=True)
WEIGHTS = HERE / 'weights'; WEIGHTS.mkdir(exist_ok=True)


def write(file, obj):
    (HERE/file).write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def rmse(y, p):
    return np.mean(np.sqrt(np.mean((y-p)**2, axis=-1)))


def choose():
    ids, x, m, y, reps, pat, outer = clone(); logs = []
    for f in range(3):
        rest = np.where(outer != f)[0]
        inner = stratify(ids[rest], pat[rest], f'midstate150-inner-{f}', 4)
        train = rest[inner != 0]; q = rest[(inner == 0) & valid(x[rest]) & valid(y[rest])]
        fit = PartialReadout(x, m, y, reps, train)
        anchor = fit.base(x[q]); current = [anchor.copy(), anchor.copy()]
        seen = [set(), set()]; stages = []; saved = dict(ids=ids[q], truth=y[q], anchor=anchor)
        for i,(kind, mode, reg) in enumerate(grid(), 151):
            for retry in range(13):
                spec = (kind, mode, reg * 1.17**retry)
                proposals = fit.candidate(q, spec)[:2]
                trials = [prior+.30*(anchor+p-prior) for prior,p in zip(current,proposals)]
                hashes = [hashlib.sha256(np.round(p, 10).tobytes()).hexdigest() for p in proposals]
                if all(h not in known and np.max(abs(tr-pr)) > 1e-10
                       for h,known,tr,pr in zip(hashes, seen, trials, current)):
                    break
            else:
                raise ValueError(f'inactive {i} fold {f}')
            row = dict(round=i, spec=spec, retries=retry)
            for j,tag in enumerate(('open', 'direct')):
                seen[j].add(hashes[j]); before = float(rmse(y[q], current[j])); after = float(rmse(y[q], trials[j]))
                keep = after < before - 1e-10
                row[tag] = dict(before=before, after=after, keep=keep,
                                max_change=float(np.max(abs(trials[j]-current[j]))), raw_sha256=hashes[j])
                saved[f'{tag}{i}'] = trials[j]
                if keep: current[j] = trials[j]
            stages.append(row)
        logs.append(dict(fold=f, train=ids[train].tolist(), dev=ids[q].tolist(), n_xy=len(fit.xy), n_xm=len(fit.xm),
                         n_anchored=len(fit.measured), rounds=stages))
        np.savez_compressed(OUT/f'dev{f}.npz', **saved)
    write('rounds.json', logs)
    print('FROZEN', [[sum(r[k]['keep'] for r in log['rounds']) for k in ('open','direct')] for log in logs], flush=True)


def ratios(logs):
    paths = []
    for group in logs:
        w = defaultdict(lambda: np.zeros(2))
        for row in group['rounds']:
            s = tuple(row['spec'])
            for i,tag in enumerate(('open', 'direct')):
                if row[tag]['keep']:
                    for value in w.values(): value[i] *= .70
                    w[s][i] += .30
        paths.append(w)
    merged = defaultdict(lambda: np.zeros(2))
    for path in paths:
        for spec, val in path.items(): merged[spec] += val / len(paths)
    return merged


def apply(x, m, y, r, train, q, weights, archive=None):
    fit = PartialReadout(x, m, y, r, train)
    base = fit.base(x[q]); eff = np.zeros_like(base); direct = base.copy(); restart = np.zeros_like(base)
    heads = {}
    for spec, (wo, wd) in weights.items():
        op, d, observed = fit.candidate(q, spec)
        eff += wo*op; direct += wd*d; restart += wo*observed
        heads[spec] = fit.heads
    if archive:
        state = {k: getattr(fit,k) for k in ('common','fit_base','ymean','mu','scale_m','center_x','scale_x','rep','first')}
        (WEIGHTS/(archive+'.pkl')).write_bytes(pickle.dumps(dict(state=state, heads=heads, mixture=dict(weights), train=train)))
    restart[~valid(m[q])] = np.nan
    return dict(common=np.broadcast_to(fit.common, base.shape), skip=base, open=base+eff, effect=eff,
                restart=base+restart, measured=restart, direct=direct)


def leakage(x,m,y,r,train,q,weights,old):
    rng=np.random.default_rng(51)
    mm=m.copy(); yy=y.copy(); rr=r.copy()
    mm[q]=rng.normal(size=mm[q].shape); yy[q]=rng.normal(size=yy[q].shape); rr[q]=rng.normal(size=rr[q].shape)
    new=apply(x,mm,yy,rr,train,q,weights)
    return max(float(np.max(abs(new[k]-old[k]))) for k in ('common','skip','direct','open','effect'))


def confirm(logs):
    ids,x,m,y,reps,_,outer=clone(); leak=[]
    for f in range(3):
        train=np.where(outer!=f)[0]; q=np.where((outer==f)&valid(x)&valid(y))[0]; w=ratios([logs[f]])
        pred=apply(x,m,y,reps,train,q,w,f'clone{f}'); leak.append(leakage(x,m,y,reps,train,q,w,pred))
        np.savez_compressed(OUT/f'clone{f}.npz', **pred, y=y[q], ids=ids[q], train=ids[train], m=m[q])
    assert max(leak)==0
    write('leakage-clone.json',{'per_outer_fold':leak})


def drug(logs, selected):
    from pretrained import get_inputs, select_direct, direct_predict
    lines_np = np.load('lung.npz'); r=lines_np['replicate']; raw=lines_np['x']; lines=lines_np['lines']
    mrep=r[:,1]-r[:,0]; m=mrep.mean(1)
    rows=json.loads(Path('menus.json').read_text()); n=1+max(row[2] for row in rows)
    outcome=np.array([[np.median([v for _,line,act,v in rows if line==l and act==a]) for a in range(n)] for l in range(len(raw))])
    outcome-=outcome.mean(1,keepdims=True)
    groups=defaultdict(list); menus=defaultdict(list)
    for block,line,action,v in rows: groups[(line,block)].append((action,v))
    for (line,_),v in groups.items():
        if len(v)>1:
            a,u=zip(*v); menus[line].append((np.array(a),np.array(u)))
    prefix='lung-selected' if selected else 'lung-rna'
    receipt={}
    if selected:
        z,_,receipt=get_inputs(ROOT/'selected/paired-natural.pt', lines, lines_np['genes'])
    w=ratios(logs); ls=[]
    for f,hold in enumerate(itertools.combinations(range(len(lines)),2)):
        q=np.array(hold); train=np.setdiff1d(np.arange(6),q); cols=np.argsort(-raw[train].mean(0),kind='stable')[:128]
        xx=z if selected else raw[:,cols]; mm=m[:,cols]; rr=mrep[:,:2,cols]
        pred=apply(xx,mm,outcome,rr,train,q,w,f'{prefix}{f}'); ls.append(leakage(xx,mm,outcome,rr,train,q,w,pred))
        rival=select_direct(xx,outcome,train,menus); pred['target_direct']=direct_predict(xx,outcome,train,q,rival)
        pred['swapped']=pred['skip']+pred['effect'][::-1]
        np.savez_compressed(OUT/f'{prefix}{f}.npz', **pred, ids=q, train=train, cols=cols)
    assert max(ls)==0
    write(prefix+'-receipt.json', dict(origins=lines.tolist(), weights=receipt, leak_max=max(ls)))


def colorectal(logs):
    external=ROOT/'external-fork'; table=np.load(external/'curves_and_predictions.npz')
    counts=json.loads((external/'count-update.json').read_text()); ent=json.loads((external/'updates.json').read_text())['measured_entropy'];w=ratios(logs)
    for line in sorted(counts):
        qidx=[table['sources'].tolist().index(f'{line}_DT_{i}') for i in range(1,5)]
        y=table['observed'][qidx]; x=np.log([[counts[line]['counts_by_flask'][f'DT{i}']] for i in range(1,5)])
        m=np.array([[ent[line][f'DT{i}_P2']-ent[line][f'DT{i}_P1']] for i in range(1,5)])
        rr=np.full((4,2,1),np.nan)
        for j in range(4):
            train=np.delete(np.arange(4),j); q=np.arange(4)
            p=apply(x,m,y,rr,train,q,w,f'crc{line}{j}')
            np.savez_compressed(OUT/f'crc{line}{j}.npz', **p, ids=q, train=train, y=y, hold=j)


if __name__=='__main__':
    import torch
    torch.set_num_threads(1)
    parser=argparse.ArgumentParser();parser.add_argument('stage', choices=['develop','confirm','lung','selected','crc']);stage=parser.parse_args().stage
    if stage=='develop': choose()
    else:
        logs=json.loads((HERE/'rounds.json').read_text()); weights=ratios(logs)
        write('frozen.json',{'protocol_sha256':hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),
                             'rounds_sha256':hashlib.sha256((HERE/'rounds.json').read_bytes()).hexdigest(),
                             'spec_weights':[dict(spec=s,open=float(v[0]), direct=float(v[1])) for s,v in weights.items()]})
        if stage=='confirm': confirm(logs)
        elif stage=='crc': colorectal(logs)
        else: drug(logs,stage=='selected')
