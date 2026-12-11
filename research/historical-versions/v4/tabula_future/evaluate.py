import argparse
import csv
import importlib.util
import json
from pathlib import Path
import numpy as np


spec = importlib.util.spec_from_file_location('previous', Path(__file__).resolve().parents[1]/'r3_deep/round5/run.py')
prior = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prior)


def main(args):
    with np.load(args.data) as input:
        x, population = input['x'].astype(np.float64)*np.log(2), input['population']
    meta = json.loads(args.data.with_suffix('.json').read_text())
    groups = meta['populations']
    pairs = prior.rows_for(groups)
    source, target, start, end = np.array([row[:4] for row in pairs]).T
    split, unit = np.array([row[4:] for row in pairs]).T
    train, validation, test = [np.flatnonzero(split == key) for key in ('train','validation','test')]
    train_cells = np.array([g['split'] for g in groups])[population]=='train'
    train_pop = np.unique(np.r_[source[train], target[train]])
    mean = prior.mean_by_population(x,population,groups)
    delta = mean[target]-mean[source]
    target_panel = mean[train_pop]
    _,_,fixed_basis = np.linalg.svd(target_panel-target_panel.mean(0),full_matrices=False)
    basis = fixed_basis[:8].T
    fixed_delta = delta@basis
    decode = prior.map_fit(fixed_delta[train],delta[train],.1)
    transitions = sorted(set(zip(start,end)))
    subsets = {key:train[(start[train]==key[0])&(end[train]==key[1])] for key in transitions}
    norm_mean = x[train_cells].mean(0)
    norm_scale = x[train_cells].std(0).clip(min=.05)
    features = {'rna':mean, 'pca8':mean@basis}
    for seed in (7,17,29):
        rng = np.random.default_rng(seed)
        normalized = (x-norm_mean)/norm_scale
        control = np.tanh(normalized@rng.normal(size=(256,64))/16)@(rng.normal(size=(64,12))/8)
        features[f'random_{seed}'] = prior.mean_by_population(control,population,groups)
        for arm in ('atlas_full','atlas_matched','cuomo'):
            with np.load(args.trained/f'{arm}_{seed}.npz') as w:
                for mode,(center,scale) in {'source':(w['center'],w['scale']), 'target_train':(norm_mean,norm_scale)}.items():
                    if mode=='target_train' and arm=='cuomo': continue
                    enc = np.tanh(((x-center)/scale)@w['w1']+w['b1'])@w['w2']+w['b2']
                    features[f'{arm}_{mode}_{seed}']=prior.mean_by_population(enc,population,groups)
    rows, results, saved = [], [], {}
    for name, feature in features.items():
        feature = (feature-feature[train_pop].mean(0))/feature[train_pop].std(0).clip(min=1e-8)
        labels = mean[target]
        if args.change_test:
            labels = labels.copy()
            labels[test]-=5000
        inputs=feature[source]
        candidates=[]
        for alpha in (.1,1,10,100):
            pred = np.empty_like(delta)
            for key,i in subsets.items():
                where = np.flatnonzero((start==key[0])&(end==key[1]))
                head = prior.map_fit(inputs[i],fixed_delta[i],alpha)
                pred[where] = mean[source[where]]+prior.mapped(decode,prior.mapped(head,inputs[where]))
            error = ((pred-labels)**2).mean(1)**.5
            candidates.append((prior.macro(error[validation],unit[validation]),alpha,error,pred))
        value,alpha,error,pred = min(candidates,key=lambda row:row[0])
        summary = {str(h):float(prior.macro(error[test][end[test]-start[test]==h],unit[test][end[test]-start[test]==h])) for h in (1,2,3)}
        by_unit = {group:float(error[test][unit[test]==group].mean()) for group in sorted(set(unit[test]))}
        results.append(dict(arm=name,alpha=alpha,validation=float(value),test=float(prior.macro(error[test],unit[test])),by_horizon=summary,by_unit=by_unit))
        saved[name]=pred[test]
        rows.extend(dict(arm=name,unit=unit[i],source=int(source[i]),target=int(target[i]),horizon=int(end[i]-start[i]),rmse=float(error[i])) for i in test)
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'unit_scores.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    np.savez_compressed(args.out/'predictions.npz',**saved)
    (args.out/'results.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description='Freeze transfer encoders and use a shared measured-endpoint readout')
    for k in ('data','trained','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--change-test',action='store_true')
    main(p.parse_args())
