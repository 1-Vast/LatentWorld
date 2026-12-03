import json
import numpy as np
import torch
from world import S,HERE,OUTERS,trained,measures
@torch.no_grad()
def assess(m,p,fr,te):
    x=p['x'];mid=m.path(x,p['days'],False)[:,1];inc=mid-x
    av=inc[fr].mean(0);ref=(x[fr].mean(0),mid[fr].mean(0))
    base=x[te]+av;delta=mid[te]-base
    path=m.path(x[te],p['days'][te],False)[:,:,:64]*p['sd']+p['mean']
    variants={'skip':base,'RNA64':torch.cat([mid[te,:64],base[:,64:]],1),
              'pretrained32':torch.cat([base[:,:64],mid[te,64:96],base[:,96:]],1),
              'phase':torch.cat([base[:,:96],mid[te,96:]],1),'all':mid[te]}
    results={}
    for key,state in variants.items():
        u=m.functional(x[te],state,ref,p['base'],p['u_scale']).numpy()
        results[key]=measures(te,{'pred':u,'path':path.numpy()})
    paired=[i for i in fr if p['mask'][i]]
    measured=S['obs_panel'].mean(2); change=measured[:,2]-measured[:,0]
    baseline=change[paired].mean(0)
    by={}
    for j,i in enumerate(te):
        if not p['mask'][i]:continue
        actual=change[i]-baseline;pred=(delta[j,:64]*p['sd']).numpy()
        by[str(i)]=dict(train_mean_rmse=float(np.linalg.norm(actual)/8),own_pred_rmse=float(np.linalg.norm(actual-pred)/8),
            cosine=float(actual@pred/(np.linalg.norm(actual)*max(np.linalg.norm(pred),1e-10))),
            predicted_to_observed_norm=float(np.linalg.norm(pred)/np.linalg.norm(actual)))
    return results,by
def main():
    torch.set_num_threads(1);result={}
    for seed in (37,89):
        allrows={};effects={}
        for j,ts in enumerate(OUTERS):
            te=list(ts);fr=[i for i in range(6) if i not in te]
            c=json.loads((HERE/f'{j}-open'/'lock.json').read_text())['config']
            m,p=trained(fr,c,'full',False,seed);out,local=assess(m,p,fr,te);effects.update(local)
            for k,v in out.items():allrows.setdefault(k,{}).update(v)
        summary={k:{s:float(np.mean([r[s] for r in v.values()])) for s in ['hit','regret','pair','contrast']} for k,v in allrows.items()}
        result[seed]=dict(state_component=summary,by_line=allrows,excess_RNA=effects,
            excess_average={k:float(np.mean([r[k] for r in effects.values()])) for k in next(iter(effects.values()))})
    (HERE/'state_components.json').write_text(json.dumps(result,indent=2,allow_nan=False))
if __name__=='__main__':main()
