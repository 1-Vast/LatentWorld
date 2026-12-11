"""Score direct and recursive group forecasts over natural observation spans."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ALPHAS = (.1, 1., 10., 100.)


def map_fit(x, y, alpha):
    center, output_center = x.mean(0), y.mean(0)
    centered = x - center
    weight = np.linalg.solve(centered.T @ centered + alpha*np.eye(x.shape[1]), centered.T @ (y-output_center))
    return center, output_center, weight


def mapped(model, x):
    center, bias, weight = model
    return (x-center) @ weight + bias


def rows_for(groups):
    lines = {(r['line'],r['day']): r['population'] for r in groups}
    return [(r['population'], target, r['day'], end, r['split'], r['unit']) for r in groups
            for end in range(r['day']+1,4) if (target := lines.get((r['line'],end))) is not None]


def encode(x, path):
    with np.load(path) as checkpoint:
        v = (x-checkpoint['center']) / checkpoint['scale']
        return np.tanh(v@checkpoint['w1']+checkpoint['b1'])@checkpoint['w2']+checkpoint['b2']


def mean_by_population(x, p, groups):
    values = np.zeros((len(groups),x.shape[1]),dtype=np.float64)
    np.add.at(values,p,x)
    return values / np.bincount(p)[:,None]


def macro(errors, units):
    return np.mean([errors[units == group].mean() for group in sorted(set(units))])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(args):
    metadata = json.loads(args.archive.with_suffix('.json').read_text())
    if sha(args.archive) != metadata['archive_sha256']:
        raise ValueError('Unexpected archive')
    ckpt_result = json.loads((args.encoder/'result.json').read_text())
    if ckpt_result['archive_sha256'] != metadata['archive_sha256']:
        raise ValueError('Encoders and endpoint archive disagree')
    for name,digest in ckpt_result['checkpoint_sha256'].items():
        if sha(args.encoder/name)!=digest:
            raise ValueError('Encoder checkpoint checksum mismatch')
    with np.load(args.archive) as data:
        x, population = data['x'].astype(np.float64), data['population']
    groups = metadata['populations']
    rows = rows_for(groups)
    source,target,first,last = np.asarray([r[:4] for r in rows],dtype=int).T
    split,unit = np.array([r[4:] for r in rows]).T
    horizon = last-first
    train,val,test = [np.flatnonzero(split==part) for part in ('train','validation','test')]
    assert len(set(unit[train]))==len(set(unit[val]))==1 and len(set(unit[test]))==3
    rna = mean_by_population(x,population,groups)*np.log(2)
    display = rna.copy()
    if args.change_test:
        display[np.unique(target[test])] -= 10000
    ends = rna[target]-rna[source]
    train_pop = np.unique(np.r_[source[train],target[train]])
    rna_train = rna[train_pop]
    center = rna_train.mean(0)
    basis = np.linalg.svd(rna_train-center,full_matrices=False)[2][:8].T
    pair_types = sorted(set(zip(first,last)))
    subsets = {(day,end): train[(first[train]==day)&(last[train]==end)] for day,end in pair_types}
    for key,values in subsets.items():
        if len(values)<8:
            raise ValueError(f'Insufficient training groups for {key}')
    pair_count = {'-'.join(map(str,key)):len(values) for key,values in subsets.items()}
    feature_set = {'rna':rna, 'pca8': (rna-center)@basis}
    if args.predictive_bottleneck:
        # Estimate the source-to-future cross-covariance after removing average
        # stage-pair differences from both sides. Only training pairs enter here.
        source_blocks, target_blocks = [], []
        for indices in subsets.values():
            left, right = rna[source[indices]], ends[indices]
            source_blocks.append(left - left.mean(0))
            target_blocks.append(right - right.mean(0))
        left, right = np.concatenate(source_blocks), np.concatenate(target_blocks)
        cross_covariance = left.T @ right / len(left)
        directions = np.linalg.svd(cross_covariance, full_matrices=False)[0][:, :8]
        feature_set['supervised_delta8'] = (rna - center) @ directions
    for seed in (7,17,29):
        rng=np.random.default_rng(seed)
        cloud=x[np.isin(population,train_pop)]
        standardized=(x-cloud.mean(0))/cloud.std(0).clip(min=.05)
        randomized=np.tanh(standardized @ rng.normal(size=(256,64))/16) @ (rng.normal(size=(64,12))/8)
        feature_set[f'random_{seed}']=mean_by_population(randomized,population,groups)
        for arm in ('reconstruct','predictive'):
            name=f'{arm}_{seed}'
            feature_set[name]=mean_by_population(encode(x,args.encoder/f'{name}.npz'),population,groups)
    records,output,arrays = [],[],{}

    def push(name, head, pred, selected=None):
        error = np.sqrt(((pred-display[target])**2).mean(1))
        rmse={str(h):float(macro(error[test][horizon[test]==h],unit[test][horizon[test]==h])) for h in (1,2,3)}
        for i in test:
            output.append(dict(arm=name,head=head,source_population=int(source[i]),target_population=int(target[i]),
                               unit=unit[i],start=int(first[i]),end=int(last[i]),rmse=float(error[i])))
        records.append(dict(arm=name,head=head,chosen_alpha=selected,validation=float(macro(error[val],unit[val])),
                            test=float(macro(error[test],unit[test])),by_horizon=rmse))
        arrays[f'{name}_{head}']=pred[test]

    push('reference','persistence',rna[source])
    shift=np.stack([ends[subsets[d,e]].mean(0) for d,e in zip(first,last)])
    push('reference','average_shift',rna[source]+shift)
    fixed=np.stack([rna[target[subsets[d,e]]].mean(0) for d,e in zip(first,last)])
    push('reference','endpoint_mean',fixed)

    for name,latent in feature_set.items():
        latent=(latent-latent[train_pop].mean(0))/latent[train_pop].std(0).clip(min=1e-8)
        original=latent[source]
        difference=latent[target]-original
        readout=map_fit(difference[train],ends[train],.1)
        by_head=defaultdict(list)
        for alpha in ALPHAS:
            direct={key:map_fit(original[idx],difference[idx],alpha) for key,idx in subsets.items()}
            rolling={}
            for day in range(3):
                idx=subsets[day,day+1]
                rolling[day]=map_fit(original[idx],latent[target[idx]],alpha)
            guarded={}
            for day,fit in rolling.items():
                u,s,v=np.linalg.svd(fit[2],full_matrices=False)
                guarded[day]=fit[0],fit[1],(u*np.minimum(s,1.0))@v
            for head in ('direct','recursive','recursive_guarded'):
                estimate=np.empty_like(original)
                for (day,end),_ in subsets.items():
                    idx=np.flatnonzero((first==day)&(last==end))
                    if head=='direct':
                        estimate[idx]=mapped(direct[day,end],original[idx])
                    else:
                        sequence=rolling if head=='recursive' else guarded
                        propagated=original[idx]
                        for step in range(day,end):
                            propagated=mapped(sequence[step],propagated)
                        estimate[idx]=propagated-original[idx]
                prediction=rna[source]+mapped(readout,estimate)
                error=np.sqrt(((prediction[val]-rna[target[val]])**2).mean(1))
                by_head[head].append((macro(error,unit[val]),alpha,prediction,direct))
        for head,options in by_head.items():
            _,alpha,prediction,direct=min(options,key=lambda row:row[0])
            push(name,head,prediction,alpha)
            if head!='direct':
                continue
            scrambled=original.copy()
            for key in subsets:
                for g in sorted(set(unit[test])):
                    idx=test[(first[test]==key[0])&(last[test]==key[1])&(unit[test]==g)]
                    scrambled[idx]=original[np.roll(idx,1)]
            estimate=np.stack([mapped(direct[d,e],scrambled[i]) for i,(d,e) in enumerate(zip(first,last))])
            push(name,'direct_source_permutation',rna[source]+mapped(readout,estimate),alpha)
    args.out.mkdir(parents=True,exist_ok=False)
    with (args.out/'unit_scores.csv').open('w',newline='',encoding='utf-8') as file:
        writer=csv.DictWriter(file,fieldnames=output[0]);writer.writeheader();writer.writerows(output)
    np.savez_compressed(args.out/'predictions.npz',**arrays)
    counts={part:{str(h):int(np.sum((split==part)&(horizon==h))) for h in (1,2,3)} for part in ('train','validation','test')}
    receipt=dict(archive_sha256=metadata['archive_sha256'],counts=counts,train_by_transition=pair_count,
                 encoder_checkpoints=ckpt_result['checkpoint_sha256'],results=records)
    (args.out/'result.json').write_text(json.dumps(receipt,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('Scored',len(output),'rows in',len(arrays),'model configurations')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path,required=True)
    parser.add_argument('--encoder',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--change-test',action='store_true')
    parser.add_argument('--predictive-bottleneck',action='store_true')
    main(parser.parse_args())
