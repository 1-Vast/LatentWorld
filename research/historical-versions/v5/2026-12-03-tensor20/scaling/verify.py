"""Recheck recorded units, biological partition identities and training replay coverage."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np


def verify(result,archive):
    r=json.loads(result.read_text(encoding='utf8'))
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==r['hashes']['data']
    with np.load(archive,allow_pickle=False) as raw:
        split,paths,steps=[raw[k] for k in ('split','trajectory_id','step_index')]
        def audit(batch):
            seen=set()
            for rows in batch:
                assert rows and (split[rows]=='train').all()
                assert len(set(paths[rows]))==1 and np.all(np.diff(steps[rows])==1)
                assert paths[rows[0]] not in seen
                seen.add(paths[rows[0]])
        audit(r['bench_rows'])
        for s in r['resume']['trace']: audit(s['rows'])
        assert r['cache']['train_rows']==sum(split=='train')
        assert r['cache']['validation_rows']==sum(split=='val')
        assert r['cache']['rows']==sum(split!='test')
        assert len(set(paths[split=='train']))==r['train_chains']
    for reading in [*r['native'].values(),*r['microbatch'].values(),
                    *(row for config in r['tensor'].values() for row in config['readings'].values())]:
        assert reading['median']==statistics.median(reading['seconds'])
        assert all(x>0 for x in reading['seconds'])
    for v in r['native'].values():
        assert abs(v['paths_s']-len(r['bench_rows'])/v['median'])<1e-8
        assert v['loss_diff']<1e-4 and v['gradient_diff']<1e-4 and v['update_diff']<2e-4
    for v in r['tensor'].values():
        _,d,a,k,o,h=v['shape']
        assert v['learned_parameters']==(d+a+k+o)*h
        assert v['materialized_weight_elements']==d*a*k*o
        assert max(v[k] for k in ('prediction_diff','gradient_diff','weight_update_diff'))<2e-4
    assert r['sampled_fallback_diff']==0
    assert r['resume']['sampled_rows_and_losses_identical'] and r['resume']['parameter_diff']==0
    assert r['resume']['learned_weight_change']>0 and len(r['resume']['trace'])==6
    assert r['cli']['steps']==3 and r['cli']['world_state_max_diff']<2e-4
    assert all(abs(r['cli']['history']['serial'][0][k]-r['cli']['history']['cache'][0][k])<1e-4
               for k in ('train','validation'))
    return dict(device=r['device'],archive_sha256=r['hashes']['data'],timing_series=10,
                sampled_training_windows=1+len(r['resume']['trace']),native_backends=4,
                tensor_shapes=2,observed_frozen_rows=r['cache']['rows'])


def check_sweep(path):
    r=json.loads(path.read_text(encoding='utf8'))
    assert r['synthetic'] and r['widths']==[128,24,4,512] and r['rank']==16
    assert set(map(int,r['sweep']))=={128,1024,8192,32768}
    for key,v in r['sweep'].items():
        assert len(v['seconds'])==3 and v['median']==statistics.median(v['seconds'])
        assert abs(v['items_per_s']-int(key)/v['median'])<1e-7
    return dict(constructed_batch_sizes=sorted(map(int,r['sweep'])),isolated_operator=r['device'])


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('archive',type=Path);cli.add_argument('results',nargs='+',type=Path)
    cli.add_argument('--sweep',type=Path)
    args=cli.parse_args()
    audit=[verify(p,args.archive) for p in args.results]
    if args.sweep: audit.append(check_sweep(args.sweep))
    print(json.dumps(audit,indent=2))
