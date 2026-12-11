"""Train and audit a four-stage native chain on compatible archived real RNA data."""
from pathlib import Path
import argparse

import json
import numpy as np
import torch
from src.world.training import TrainConfig, pretrain, fit_endpoint, read, file_hash
from src.world.trajectory import fit_transition, load_stepper, advance, paths
from src.world.config import WorldConfig
from src.world.data import Archive
from src.world.blocks import masked_mean
from src.tasks.rna_prediction import decoded_rna_mean

def main(src, out):
    static=src/'production/inputs/static.npz'
    natural=src/'production/inputs/edges.npz'
    single=src/'drug/wells.npz'
    chains=src/'drug/chains.npz'
    config=json.loads((src/'production/config.json').read_text())
    a=Archive(chains,'endpoint')
    def cfg(steps):
        return TrainConfig(device='cuda', steps=steps, seed=7, eval_every=20, batch=8, cap=16, flow_steps=3)
    par=out/'1a.pt'; base=out/'1b.pt'
    pretrain(static,par,cfg(100),world_config=WorldConfig.small(a.genes,**config))
    fit_transition(natural,par,base,cfg(120))
    results={}; files={}; diagnostics={}; yr={}
    t=paths(a,'test')
    assert all(len(ix)==2 for ix in t)
    pairs=np.asarray(t); i,j=pairs.T
    common=dict(groups=a.groups[i], pairs=pairs, conditions=a.data['condition_id'][j])
    def eval_ck(checkpoint,tag):
        m,p,stats=load_stepper(checkpoint,'cuda')
        with torch.no_grad():
            first=a.batch(i,stats,'cuda');state=m.world.initial_state(first['source'])
            mid=advance(m,state,first,a.source_kind)
            second=a.batch(j,stats,'cuda');end=advance(m,mid,a.schedule_batch(j,'cuda'),'pretreatment')
            restart=m.world.initial_state(second['source'])
            re=advance(m,restart,a.schedule_batch(j,'cuda'),'pretreatment')
            x=masked_mean(stats.inverse(first['source']['x']),first['source']['valid'])
            y=masked_mean(stats.inverse(second['target']['x']),second['target']['valid'])
            def readout(s):return stats.inverse(decoded_rna_mean(m.world,s))
            raw={name:v.cpu().numpy() for name,v in dict(open=readout(end),restart=readout(re),persistent=x,anchored=x+readout(end)-readout(state)).items()}
            truth=y.cpu().numpy()
            for name,v in raw.items():
                e=np.sqrt(np.mean((v-truth)**2,axis=1))
                by={str(g):float(e[common['groups']==g].mean()) for g in np.unique(common['groups'])}
                results[tag+'/'+name]={'mean':float(np.mean(list(by.values()))),'groups':by}
                yr[tag+'/'+name]=v
            yr['truth']=truth
            return p
    first=read(par); second=read(base)
    for mode in ('inherit','reset'):
        drug=out/(mode+'-2a.pt');seq=out/(mode+'-2b.pt')
        fit_endpoint(single,base,drug,cfg(120),transfer=mode)
        mid=eval_ck(drug,mode+'_2a')
        fit_transition(chains,drug,seq,cfg(100),horizon=2)
        last=eval_ck(seq,mode+'_2b')
        p=[first,second,mid,last];ck=[par,base,drug,seq]
        for i0 in range(1,4):
            assert p[i0]['parent_hash']==file_hash(ck[i0-1])
        enc=[k for k in first['world_state'] if k.startswith(('encoder.','decoder.'))]
        assert all(torch.equal(p0['world_state'][k].cpu(),first['world_state'][k].cpu()) for k in enc for p0 in p)
        diagnostics[mode]={'verified_parent_hashes':3,'frozen_encoder_decoder_tensors':len(enc),
          'base_changed_tensors':len(second['base_initial_state']),'2B_transition_changed':sum(not torch.equal(mid['world_state'][k],last['world_state'][k]) for k in mid['world_state'] if k.startswith('transition.'))}
        files[mode]=[file_hash(c) for c in ck]
    np.savez_compressed(out/'predictions.npz',**yr,**common)
    receipt=dict(results=results,diagnostics=diagnostics,hashes=files, n_paths=len(t), n_groups=len(set(common['groups'])), n_drugs=len(set(common['conditions'])),
        chain_indices=pairs.tolist(),source_kind=a.source_kind, protocol=a.protocol,archive_hashes={str(v.name):file_hash(v) for v in [static,natural,single,chains]})
    (out/'summary.json').write_text(json.dumps(receipt,indent=2))
    print({k:round(v['mean'],5) for k,v in results.items()},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('output',type=Path);v=p.parse_args();main(v.base,v.output)

