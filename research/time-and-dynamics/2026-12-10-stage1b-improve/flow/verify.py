"""Read frozen predictions only; verify held-out scores and new projection directions."""
import argparse
import json
from pathlib import Path
import numpy as np

LEVELS=np.array([.1,.3,.5,.7,.9])

def quant(x):
    return np.quantile(x,LEVELS,axis=0).T.ravel()

def summarise(error, group):
    vals={g:float(np.mean(error[group==g])) for g in np.unique(group)}
    return {'rmse':float(np.mean(list(vals.values()))),'groups':vals}

def main(path, out):
    with np.load(path) as f:
        y=f['target_x']
        valid=f['target_valid']
        group=f['group_id']
        split=f['split']
    summary=json.loads((out/'summary.json').read_text())
    rng=np.random.default_rng(131203)
    dirs=rng.normal(size=(32,48))
    dirs/=np.linalg.norm(dirs,axis=0)
    result={}
    for study in ('Cuomo','Jerber'):
        for mode in ('open','direct'):
            k=f'{study}/{mode}';result[k]={}
            with np.load(out/f'winner_{study}_{mode}_test.npz') as p:
                i,j,genes=p['i'],p['j'],p['genes']
                assert np.all(split[i]=='test')
                obs=[y[row,valid[row]][:,genes] for row in j]
                q=np.stack([quant(z) for z in obs])
                np.testing.assert_allclose(q,p['truth'])
                real_proj=np.stack([quant(z@dirs) for z in obs])
                for condition in (['own','common','measured','swap'] if mode=='open' else ['own']):
                    cloud=p['cloud' if condition=='own' else condition+'_cloud']
                    # Swaps are first averaged within query, then within culture.
                    if condition=='swap':
                        rows=p['swap_row']
                        ix=np.array([{r:k for k,r in enumerate(i)}[row] for row in rows])
                    else:
                        rows=i
                        ix=np.arange(len(i))
                    projected=np.stack([quant(z@dirs) for z in cloud])
                    marginal=np.stack([quant(z) for z in cloud])
                    e=np.sqrt(np.mean((marginal-q[ix])**2,axis=1))
                    ep=np.sqrt(np.mean((projected-real_proj[ix])**2,axis=1))
                    em=np.array([e[rows==row].mean() for row in i])
                    eproj=np.array([ep[rows==row].mean() for row in i])
                    metric=summarise(em,group[i])
                    np.testing.assert_allclose(metric['rmse'],summary[study][mode+'_test']['metrics'][condition]['rmse'],rtol=1e-5)
                    result[k][condition]={'new_projection':summarise(eproj,group[i]),'marginal':metric,'fraction_negative':float((cloud<0).mean())}
    (out/'verification.json').write_text(json.dumps(result,indent=2))
    print('verified',len(result))

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('edges');p.add_argument('output',type=Path)
    args=p.parse_args();main(args.edges,args.output)
