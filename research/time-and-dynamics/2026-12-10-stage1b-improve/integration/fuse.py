"""Insert a frozen static projector inside both steps of the validation-selected neural flow."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata
from scipy.spatial import cKDTree

BASE = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(BASE/'flow'))
from run import Data, Field, ROUNDS, DEVICE, LEVELS, quant, tensor

def lift(bag, changes):
    ranks=(rankdata(bag,axis=0,method='average')-.5)/len(bag)
    return np.column_stack([np.interp(ranks[:,k],LEVELS,v) for k,v in enumerate(changes.reshape(-1,len(LEVELS)))])

def main():
    data=Data(sys.argv[2])
    ext=np.load(BASE/'external/hues8_edges.npz')
    weights=np.load(BASE/'geometry/out/weights.npz')
    assert np.array_equal(weights['genes'],data.genes)
    fsum=json.loads((BASE/'flow/out/summary.json').read_text())
    gsum=json.loads((BASE/'geometry/out/summary.json').read_text())['full']
    factor=.5
    out={}; full={}
    for study in ('Cuomo','Jerber'):
        cfg=next(c for c in ROUNDS if c[0]==fsum[study]['open_val']['winner'])
        assert not cfg[1], 'This direct displacement comparison requires an empirical start.'
        model=Field(cfg[1],cfg[5],cfg[6]).to(DEVICE)
        model.load_state_dict(torch.load(BASE/'flow/out'/f'{cfg[0]}_open.pt',map_location=DEVICE,weights_only=True));model.eval()
        tag=f"{study}_all_{gsum[study]['alpha']}_local"
        refs=dict(zip(map(tuple,weights[tag+'_schedules']),weights[tag+'_common']))
        axes=weights[study+'_axes'];tree=cKDTree(weights[study+'_anchors'])
        order=np.random.default_rng(1321).permutation(len(axes))
        def step(z,clock,mode):
            with torch.no_grad():
                end=(model.advance(tensor(z)/data.scale,tensor(clock),data.noise)*data.scale).cpu().numpy()
            if mode=='raw':return end
            fixed=[]
            for x,y,tag in zip(z,end,clock):
                drift=lift(x,refs[tuple(tag)])
                u=y-x-drift
                ids=tree.query(x)[1];p=axes[order[ids] if mode=='wrong' else ids]
                geom=np.einsum('ndk,nk->nd',p,np.einsum('ndk,nd->nk',p,u))
                if mode=='iso': corr=factor*u
                elif mode=='trace':corr=(factor+(1-factor)*p.shape[-1]/p.shape[-2])*u
                else:corr=factor*u+(1-factor)*geom
                fixed.append(x+drift+corr)
            return np.stack(fixed)
        for sp in ('val','test','external'):
            if sp=='external':
                if study!='Cuomo':continue
                pairs=np.array([v[k:k+2] for g in sorted(set(ext['group_id'])) for v in [np.flatnonzero(ext['group_id']==g)[np.argsort(ext['step_index'][ext['group_id']==g])]] for k in range(len(v)-1)])
                i,j=pairs.T
                assert ext['source_observed'][:,data.genes].all() and ext['target_observed'][:,data.genes].all() and ext['source_valid'].all() and ext['target_valid'].all()
                x=ext['source_x'][i][:,:,data.genes];truth=np.stack([quant(v) for v in ext['target_x'][j][:,:,data.genes]])
                clock=np.c_[ext['source_time_hours'],ext['elapsed_hours']]/24;groups=ext['group_id'][i]
            else:
                i,j=data.pairs[(data.role[data.pairs[:,0]]==sp)&(data.study[data.pairs[:,0]]==study)].T
                x=data.cloud['source'][i].cpu().numpy();truth=data.q['target'][j];clock=np.c_[data.t,data.h];groups=data.group[i]
            for mode in ('raw','iso','trace','local','wrong'):
                p=step(step(x,clock[i],mode),clock[j],mode)
                q=np.stack([quant(v) for v in p]);errs=np.sqrt(((q-truth)**2).mean(1))
                by={v:float(errs[groups==v].mean()) for v in sorted(set(groups))}
                key=f'{study}/{sp}/{mode}'
                out[key]={'mean':float(np.mean(list(by.values()))),'groups':by}
                full[key]=q
                if mode=='raw' and sp!='external':
                    np.testing.assert_allclose(out[key]['mean'],fsum[study]['open_'+sp]['metrics']['own']['rmse'],atol=2e-5)
            full[f'{study}/{sp}/pairs']=np.c_[i,j]
    dest=BASE/'integration'
    (dest/'summary.json').write_text(json.dumps(out,indent=2))
    np.savez_compressed(dest/'predictions.npz',**full)
    print({k:round(v['mean'],5) for k,v in out.items() if '/val/' not in k})

if __name__=='__main__':main()
