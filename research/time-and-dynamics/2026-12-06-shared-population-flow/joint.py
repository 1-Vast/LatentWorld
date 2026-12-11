"""Fixed integration check on every two-edge window with the same particle CFM."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).parent / 'flow'))
import run as flow


def paths(data, cohort, projection):
    genes, center, axes = (projection[k] for k in ('genes','center','axes'))
    selected = np.flatnonzero(data['background_id'] == cohort)
    bags = {}
    for i in selected:
        for side in ('source','target'):
            key = data[side+'_id'][i]
            if key in bags:
                continue
            cells = data[side+'_x'][i][data[side+'_valid'][i]][:, genes]
            ids = np.random.default_rng(124+i).choice(len(cells),flow.N,replace=len(cells)<flow.N)
            bags[key] = (cells[ids]-center)@axes
    tracks, schedules, groups, roles, names = [], [], [], [], []
    for name in np.unique(data['trajectory_id'][selected]):
        edges = selected[data['trajectory_id'][selected]==name]
        edges = edges[np.argsort(data['step_index'][edges])]
        for a,b in zip(edges,edges[1:]):
            assert data['target_id'][a] == data['source_id'][b]
            tracks.append([bags[data['source_id'][a]],bags[data['target_id'][a]],bags[data['target_id'][b]]])
            schedules.append([data['source_time_hours'][a],data['elapsed_hours'][a],data['elapsed_hours'][b]])
            groups.append(data['group_id'][a]); roles.append(data['split'][a]); names.append(f'{name}/{a}')
    return flow.tensor(tracks),flow.tensor(schedules),np.array(groups),np.array(roles),names


def main(data_path, output):
    flow.DEVICE=torch.device('cuda'); torch.set_num_threads(2)
    noise=flow.tensor(np.random.default_rng(602).normal(size=(1,flow.N,flow.D)))
    def dirs(seed,n):
        v=flow.tensor(np.random.default_rng(seed).normal(size=(flow.D,n)))
        return v/v.norm(dim=0)
    with np.load(data_path) as a:
        keys=('source_x','target_x','source_valid','target_valid','background_id','source_id','target_id','step_index','trajectory_id','group_id','source_time_hours','elapsed_hours','split')
        data={k:a[k] for k in keys}
    results={}
    for cohort in ('Cuomo','Jerber'):
        folder=output/cohort;folder.mkdir(exist_ok=True,parents=True)
        with np.load(Path(__file__).parent/'flow/out'/cohort/'projection.npz') as proj:
            x,t,g,split,names=paths(data,cohort,proj)
        tr=split=='train';te=split=='test'; assert not(set(g[tr])&set(g[te]))
        # R09 fixed for all cohorts. The direct comparator uses the same CFM and distribution loss.
        for mode in ('shared','direct','phase_blind'):
            config=flow.ROUNDS[14 if mode=='direct' else 8]; schedule=t.clone()
            if mode=='phase_blind': schedule[:,0]=0
            # Blind second-step start must also be masked. Keep only the real segment duration.
            base=flow.schedules
            if mode=='phase_blind':
                def blind(times):
                    clocks=base(times)
                    return tuple(torch.cat((torch.zeros_like(s[:,:1]),s[:,1:]),1) for s in clocks)
                flow.schedules=blind
            model=flow.fit(x[tr],schedule[tr],g[tr],config,noise,dirs(603,32),120)
            torch.save(model.state_dict(),folder/(mode+'.pt'))
            with torch.no_grad():
                means=x[tr,0].mean(1); test=x[te]; tm=t[te]; train=t[tr]; estimates={}
                for label in (('known','inferred','schedule') if mode!='phase_blind' else ('blind',)):
                    errors=[]; saved=[]; clocks=[]
                    for j in range(len(test)):
                        same=(train[:,1:]==tm[j,1:]).all(1); starts=train[same,0].unique(); assert len(starts)
                        logits=torch.stack([-((means[same & (train[:,0]==s)].mean(0)-test[j,0].mean(0))**2).mean() for s in starts]); prob=torch.softmax(logits/.25,0)
                        if label=='known': prob=(starts==tm[j,0]).float()
                        if label in ('schedule','blind'): prob=torch.ones_like(prob)/len(prob)
                        pred=[]
                        for s in starts:
                            sched=tm[j:j+1].clone();sched[:,0]=s;a,b,c=flow.schedules(sched)
                            def advance(z,clock): return flow.advance(model,z,clock,config[1],0,4,noise)
                            pred.append(advance(test[j:j+1,0],c) if mode=='direct' else advance(advance(test[j:j+1,0],a),b))
                        # Exact phase mixture evaluated via quadrature on projected weighted empirical CDFs.
                        v=dirs(604,64); cloud=torch.cat(pred,1)[0]@v; order=cloud.argsort(0); weights=(prob[:,None].expand(-1,flow.N).reshape(-1)/flow.N)[order]; cdf=weights.cumsum(0).T.contiguous(); levels=(torch.arange(flow.N,device=t.device)+.5)/flow.N
                        ix=torch.searchsorted(cdf,levels.expand(64,-1).contiguous()).clamp_max(len(cloud)-1); quant=cloud.sort(0).values.T.gather(1,ix); truth=(test[j,2]@v).sort(0).values.T
                        errors.append((quant-truth).square().mean().sqrt().item());saved.append(quant.cpu().numpy());clocks.append([starts.tolist(),prob.tolist()])
                    errors=np.asarray(errors); group={k:float(errors[g[te]==k].mean()) for k in np.unique(g[te])};estimates[label]={'macro':float(np.mean(list(group.values()))),'groups':group,'windows':len(errors),'phase':clocks};np.savez_compressed(folder/(mode+'_'+label+'.npz'),quantiles=saved,errors=errors,names=np.array(names)[te])
                results[cohort+'/'+mode]=estimates
            flow.schedules=base
        (output/'results.json').write_text(json.dumps(results,indent=2))

if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
