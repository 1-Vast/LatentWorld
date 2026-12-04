"""Closed-form action/state transfer probes with complete chemical and line holdouts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SOURCE = Path('/root/autodl-tmp/lcw_cvaction10_20261203.v3IwNK/data.npz')
METHODS = ('vehicle', 'common', 'additive', 'shared', 'direct')


def groups(labels, buckets):
    keys = sorted(np.unique(labels), key=lambda k: hashlib.sha256(('fivephase/v1/'+k).encode()).digest())
    mapping = {key: n % buckets for n, key in enumerate(keys)}
    return np.array([mapping[k] for k in labels])


def axes(x, count):
    center = x.mean(0)
    _, _, vt = np.linalg.svd(x - center, full_matrices=False)
    projection = vt[:count].T
    scale = np.maximum(((x-center) @ projection).std(0), .05)
    return center, projection / scale


class Transfer:
    def __init__(self, x, fp, y, dose, h):
        self.x0, self.xproj = axes(x, 4)
        self.f0, self.fproj = axes(np.unique(fp, axis=0), 16)
        dim = self.xproj.shape[1] + self.fproj.shape[1] + 6
        self.random = np.random.default_rng(410).normal(size=(dim, 64)) / np.sqrt(dim)
        self.weights = {}
        self.means = {}
        self.intercept = (y-x).mean(0)
        for name, mat in self.features(x,fp,dose,h).items():
            self.means[name] = mat.mean(0)
            centered = mat-self.means[name]
            # Fixed n-scaled regularization permits comparisons across train budgets.
            cov = centered.T @ centered + .05 * len(x) * np.eye(mat.shape[1])
            self.weights[name] = np.linalg.solve(cov, centered.T @ (y-x-self.intercept))

    def features(self,x,fp,dose,h):
        s = np.tanh((x-self.x0) @ self.xproj)
        a = np.tanh((fp-self.f0) @ self.fproj)
        d = np.log10(dose*100) / 3
        clock = h / 72
        meta = np.column_stack((d,d*d,clock,clock*clock,clock*d, np.sqrt(d.clip(0))))
        # Fingerprints rather than chemical identifiers remain available outside train.
        effect = a * (.1 + d[:,None])
        main = np.column_stack((meta,s,a,effect,effect*clock[:,None]))
        interaction = (s[:,:,None]*effect[:,None,:]).reshape(len(x),-1)
        direct = np.tanh(np.column_stack((s,a,meta)) @ self.random)
        return {'common':meta,'additive':main,'shared':np.column_stack((main,interaction)),
                'direct':np.column_stack((main,direct,fp*(.1+d[:,None]),x-self.x0))}

    def predict(self, name, x, fp, dose, h):
        if name=='vehicle':
            return x.copy()
        f = self.features(x,fp,dose,h)[name]
        return x+self.intercept+(f-self.means[name]) @ self.weights[name]

    def save(self,path):
        np.savez_compressed(path,x0=self.x0,xproj=self.xproj,f0=self.f0,
            fproj=self.fproj,random=self.random,intercept=self.intercept,
            **{'w_'+k:v for k,v in self.weights.items()},**{'m_'+k:v for k,v in self.means.items()})


def run(out):
    out.mkdir(exist_ok=True,parents=True)
    d=np.load(SOURCE)
    x, y, fp, dose, drug, h, bg = [d[k] for k in ('x','y','fp','dose','drug','h','bg')]
    chemical_fold=groups(drug,5)
    phase24=h==24
    tables={}
    splits=[]
    for regime in ('drug','line','crossed'):
        setting={k:np.full_like(y,np.nan) for k in METHODS}
        drug_folds=range(5) if regime!='line' else [None]
        lines=np.unique(bg) if regime!='drug' else [None]
        for fold in drug_folds:
            for line in lines:
                tr,te=phase24.copy(),phase24.copy()
                if fold is not None:
                    tr &= chemical_fold!=fold
                    te &= chemical_fold==fold
                    assert not set(drug[tr]) & set(drug[te])
                if line is not None:
                    tr &= bg!=line
                    te &= bg==line
                    assert not set(bg[tr]) & set(bg[te])
                key=f'{regime}-{fold}-{line}'
                fit=Transfer(x[tr],fp[tr],y[tr],dose[tr],h[tr])
                fit.save(out/f'weights-{key}.npz')
                np.savez(out/f'split-{key}.npz',train=np.flatnonzero(tr),test=np.flatnonzero(te))
                for k in METHODS:
                    setting[k][te]=fit.predict(k,x[te],fp[te],dose[te],h[te])
                splits.append(dict(key=key,train=int(tr.sum()),test=int(te.sum())))
        assert all(np.isfinite(v[phase24]).all() for v in setting.values())
        tables.update({regime+'_'+k:v[phase24] for k,v in setting.items()})
    np.savez_compressed(out/'rna-pred.npz',rows=np.flatnonzero(phase24),**tables)
    p,q=d['pairs'].T
    assert np.all(drug[p]==drug[q]) and np.all(chemical_fold[p]==chemical_fold[q])
    assert np.all(h[p]==24) and np.all(h[q]==72) and (bg[p]=='A549').all()
    drug_folds=chemical_fold[p]
    paths={}
    for fold in range(5):
        a=np.flatnonzero(phase24 & (chemical_fold!=fold))
        u,v=p[drug_folds!=fold],q[drug_folds!=fold]
        test=drug_folds==fold
        t,e=p[test],q[test]
        assert not set(drug[a]) & set(drug[t]) and not set(drug[u]) & set(drug[t])
        source=np.vstack((x[a],y[u],x[u]))
        target=np.vstack((y[a],y[v],y[v]))
        row=np.r_[a,u,u]
        hours=np.r_[h[a],h[v]-h[u],h[v]]
        fit=Transfer(source,fp[row],target,dose[row],hours)
        fit.save(out/f'weights-chain-{fold}.npz')
        np.savez(out/f'split-chain-{fold}.npz',single=a,p=p[~test],q=q[~test],test=np.flatnonzero(test))
        for k in METHODS:
            mid=fit.predict(k,x[t],fp[t],dose[t],h[t])
            queries={'open':(mid,h[e]-h[t]),'direct':(x[t],h[e]),
                'restart':(y[t],h[e]-h[t]),'bypass':(x[t],h[e]-h[t])}
            # Average first-stage shift from training paths only. Condition on dose.
            newmid=x[t].copy()
            for dd in np.unique(dose[t]):
                train=u[dose[u]==dd]
                train=train if len(train) else u
                newmid[dose[t]==dd]+=np.mean(y[train]-x[train],axis=0)
            queries['skip']=(newmid,h[e]-h[t])
            for kind,(state,delta) in queries.items():
                name=k+'_'+kind
                if name not in paths:
                    paths[name]=np.full((len(p),x.shape[1]),np.nan)
                paths[name][test]=fit.predict(k,state,fp[t],dose[t],delta)
    assert all(np.isfinite(v).all() for v in paths.values())
    np.savez_compressed(out/'chain-pred.npz',p=p,q=q,**paths)
    (out/'splits.json').write_text(json.dumps(splits,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('results'))
    run(parser.parse_args().out)
