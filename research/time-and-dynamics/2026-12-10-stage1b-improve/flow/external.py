"""External zero-fit batch test using the Cuomo validation winners and fixed axes."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from run import Data, Field, ROUNDS, DEVICE, evaluate, quant, tensor

def main(formal, external, out):
    data=Data(formal)
    n=len(data.study)
    with np.load(external) as e, np.load(formal) as f:
        np.testing.assert_array_equal(f['feature_names'],e['feature_names'])
        assert e['source_observed'][:,data.genes].all() and e['target_observed'][:,data.genes].all()
        for field,key in [('role','split'),('group','group_id'),('study','background_id')]:
            setattr(data,field,np.concatenate([getattr(data,field),e[key]]))
        for field,key in [('t','source_time_hours'),('h','elapsed_hours')]:
            setattr(data,field,np.concatenate([getattr(data,field),e[key]/24]))
        for side,attr in [('source','x'),('target','y')]:
            bag=e[side+'_x'][:,:,data.genes]
            assert e[side+'_valid'].all() and bag.shape[1]==64
            setattr(data,attr,torch.cat([getattr(data,attr),tensor(bag)/data.scale]))
            data.q[side]=np.vstack([data.q[side],np.stack([quant(x) for x in bag])])
            data.pq[side]=np.vstack([data.pq[side],np.stack([quant(x@data.proj) for x in bag])])
        pairs=[]
        for g in np.unique(e['group_id']):
            ix=np.flatnonzero(e['group_id']==g)
            ix=ix[np.argsort(e['step_index'][ix])]
            assert np.all(e['target_id'][ix[:-1]]==e['source_id'][ix[1:]])
            pairs.extend(zip(ix[:-1]+n,ix[1:]+n))
        data.pairs=np.vstack([data.pairs,np.array(pairs)])
    # Restrict the evaluator to external test queries. Reference displacements come only
    # from train Cuomo at exactly the same elapsed time and source-phase duration.
    data.role=np.where((np.arange(len(data.role))<n)&(data.role=='test'),'unused',data.role)
    data.study=np.where(np.arange(len(data.role))>=n,'Cuomo',data.study)
    summary=json.loads((out/'summary.json').read_text());res={}
    for mode in ('open','direct'):
        name=summary['Cuomo'][mode+'_val']['winner']
        cfg=next(q for q in ROUNDS if q[0]==name)
        model=Field(cfg[1],cfg[5],cfg[6]).to(DEVICE)
        model.load_state_dict(torch.load(out/f'{name}_{mode}.pt',map_location=DEVICE))
        score,arr=evaluate(data,model.eval(),mode=='direct','test','Cuomo',audit=mode=='open')
        for k in ('i','j','swap_row','swap_from'):
            if k in arr: arr[k]=arr[k]-n
        np.savez_compressed(out/f'external_{mode}.npz',**arr,genes=data.genes,levels=np.array([.1,.3,.5,.7,.9]))
        res[mode]={'winner':name, 'metrics':score,'windows':len(arr['i'])}
    (out/'external.json').write_text(json.dumps(res,indent=2))
    print(json.dumps({k:{c:v['rmse'] for c,v in res[k]['metrics'].items()} for k in res}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('formal');p.add_argument('external');p.add_argument('output',type=Path)
    a=p.parse_args();main(a.formal,a.external,a.output)
