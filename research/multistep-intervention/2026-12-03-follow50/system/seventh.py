import json
from pathlib import Path
import numpy as np
import torch
from world import S,HERE,trained,T,BASE,CANDIDATES
from prepare import FUSION,load_encoder,_encode
import sys
sys.path.insert(0, str(HERE))
from verify import group_metrics,rawgroups

def consensus(mode):
    conf=BASE.copy()
    locks=[json.loads((HERE/f'{j}-{mode}/lock.json').read_text())['config'] for j in range(3)]
    for k,v in CANDIDATES:
        if sum(c[k]==v for c in locks)>=2:conf[k]=v
    return conf
def main():
    torch.set_num_threads(1)
    raw=np.load(HERE.parent/'functional/raw/seventh.npz');gen=raw['genes'];vals=raw['expr']
    d=dict(zip(gen,vals));available=[g for g in S['gene_symbols'] if g in d]
    aa=np.array([d[g] for g in available]);counts=np.expm1(np.log(2.)*aa).clip(0)
    lc=np.log1p(1.e4*counts/max(counts.sum(),1))
    train=list(range(6));results={};bundle={};configs={}
    panel=np.array([d.get(g,float(S['source_panel'][:,j].mean())) for j,g in enumerate(S['genes'])])
    for mode in ('open','direct'):
        c=consensus(mode);configs[mode]=c;direct=mode=='direct'
        for arm,file,seed in [('full',FUSION/'full-best.pt',37),('full',FUSION/'full-best.pt',89),('rna',FUSION/'rna-best.pt',37)]:
            z,t=_encode(load_encoder(file),lc[None,:],np.array(available),'logcp10k',arm=='full')
            m,p=trained(train,c,arm,direct,seed);m.eval();norm=p['norm']
            v=(np.r_[panel,z[0]]+c['offset']*norm['offset']-norm['mean'])/norm['scale']
            tau=np.clip((v[:64]-norm['phase_mu'])@norm['phase_coef']+norm['phase_center'],-.5,1.5)
            src=T(np.r_[v,tau])[None,:]
            with torch.no_grad():
                mids=p['x'] if direct else m.path(p['x'],p['days'],False)[:,1]
                a=src if direct else m.rstep(src,T([24.]),1,1,False)
                mid=src if direct else m.rstep(a,T([480.]),2,2,False)
                ref=[p['x'].mean(0),mids.mean(0)]
                states={'pred':mid,'skip':src+(mids-p['x']).mean(0),'unchanged':src}
                for key,ms in states.items():
                    pred=m.functional(src,ms,ref,p['base'],p['u_scale'])[0].numpy()
                    name=f'{mode}_{arm}_{seed}_{key}';results[name]=group_metrics('II-18',pred[1]);bundle[name]=pred
                swapped=torch.cat([m.functional(src,src+(mids-p['x'])[j],ref,p['base'],p['u_scale']) for j in train])
                name=f'{mode}_{arm}_{seed}_swapped_average'
                results[name]=group_metrics('II-18',swapped.mean(0)[1].numpy());bundle[name]=swapped.numpy()
                key=f'{mode}_{arm}_{seed}';bundle[key+'_middle']=mid.numpy();bundle[key+'_origin']=src.numpy()
            torch.save(dict(transition=m.native.transition.state_dict(),context=m.ctx.state_dict(),basis=m.basis.state_dict(),drug=m.drug.detach(),read=m.read.state_dict(),normalization=norm),HERE/('seventh_'+key+'.pt'))
    bundle['common']=S['utility'].mean(0);results['common']=group_metrics('II-18',bundle['common'][1])
    assert all(a['groups']==3 for a in results.values())
    np.savez_compressed(HERE/'seventh_predictions.npz',**bundle)
    obj=dict(rule='At least two of three original development folds selected each parameter. Refit six; no new selection on seventh.',available_genes=len(available),native_panel=sum(g in d for g in S['genes']),two_parent_replicate_r=float(np.corrcoef(*raw['replicas'])[0,1]),source='GSE65420',configs=configs,results=results)
    (HERE/'seventh.json').write_text(json.dumps(obj,indent=2,allow_nan=False));print(obj['results'])
if __name__=='__main__':main()
