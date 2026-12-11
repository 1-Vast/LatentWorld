"""Score archived forecasts against formal RNA arrays, independently of the fitting code."""
from pathlib import Path
import json,sys
import numpy as np

def main(data,folder):
    folder=Path(folder);old=json.loads((folder/'paired.json').read_text());new={}
    arrays=np.load(folder/'predictions.npz');w=np.load(folder/'weights.npz');diff=[]
    with np.load(data) as f:
        m=f['target_valid'];ex=f['target_x'];src=f['source_x'];sm=f['source_valid'];g=f['group_id'];c=f['background_id'];s=f['split'];duration=f['elapsed_hours']
        physical=f['source_canonical_donor_id'];times=f['source_time_hours'];end=f['target_id'];start=f['source_id'];sequence=f['trajectory_id']
        rec={'express_unit':f['expression_unit'].tolist(),'observation_unit':f['observation_unit'].tolist(),'normalization_target_sum':f['normalization_target_sum'].tolist(),'per_source':{}}
        for study in old:
            ii,jj=arrays[study+'_eval_pairs'].T;gg=g[ii]
            assert np.all(end[ii]==start[jj]) and np.all(sequence[ii]==sequence[jj]) and np.all(s[ii]=='test') and np.all(s[jj]=='test')
            tr=(s=='train')&(c==study); va=(s=='val')&(c==study);te=(s=='test')&(c==study);units={}
            for name,v in [('train',tr),('val',va),('test',te)]:
                units[name]={'edges':int(v.sum()),'groups':int(len(np.unique(g[v]))),'donors':int(len(np.unique(physical[v]))),'two_step_windows':len(arrays[study+'_eval_pairs']) if name=='test' else None}
            for axis in (g,physical):
                assert not(set(axis[tr])&set(axis[te])) and not(set(axis[va])&set(axis[te])) and not(set(axis[tr])&set(axis[va]))
            for held in np.unique(g[tr]):
                r=w[f'{study}_excluded_{held}_source_rows'];p=w[f'{study}_excluded_{held}_pair_ids']
                assert np.all(tr[r]) and np.all(tr[p]) and not np.any(g[r]==held) and not np.any(g[p]==held)
            target={name:np.stack([v[ok][:,w[genes]].mean(axis=0) for v,ok in zip(ex[jj],m[jj])]) for name,genes in [('A','taskA'),('B','taskB')]}
            mids=np.stack([np.quantile(v[ok][:,w['panel']],[.1,.3,.5,.7,.9],axis=0).T.flatten() for v,ok in zip(src[jj],sm[jj])])
            new[study]={}
            def ck(label,errs,prev):
                groups={str(h):float(np.mean(errs[gg==h])) for h in np.unique(gg)}
                val=float(np.mean(list(groups.values())))
                diff.extend([abs(v-prev['groups'][k]) for k,v in groups.items()]);diff.append(abs(val-prev['mean']));new[study][label]=val
            for task in ('A','B'):
                for method,prev in old[study]['targets'][task].items():
                    p=arrays[f'{study}_{task}_{method}'];ck(task+'_'+method,np.linalg.norm(p-target[task],axis=1)/np.sqrt(32),prev)
            for key,panel in old[study]['rank'].items():
                state=arrays[f'{study}_{key}_mid']
                ck(key+'_mid',np.linalg.norm(state-mids,axis=1)/np.sqrt(160),panel['midpoint'])
                for task in ('A','B'):
                    p=arrays[f'{study}_{key}_{task}']
                    ck(key+'_'+task,np.linalg.norm(p-target[task],axis=1)/np.sqrt(32),panel[task])
                    if key.endswith('_4'):
                        per_obs=[]
                        for k,row in enumerate(ii):
                            pp=arrays[f'{study}_{key}_{task}_swap_{k}'];other=(gg!=gg[k])&(times[ii]==times[row])&(duration[ii]==duration[row])&(duration[jj]==duration[jj[k]])
                            assert other.sum()==len(pp);per_obs.append(np.mean(np.linalg.norm(pp-target[task][k],axis=1)/np.sqrt(32)))
                        ck(key+'_'+task+'_swap',np.asarray(per_obs),panel[task+'_swap'])
            rec['per_source'][study]={'units':units,'durations':np.unique(np.c_[duration[ii],duration[jj],duration[ii]+duration[jj]],axis=0).tolist(),'distinct_trajectories':int(len(set(sequence[ii]))),'crossfit_excluded_all_groups':True}
    rec.update(checked=len(diff),max_abs_error=max(diff),scores=new);assert max(diff)<1e-9
    (folder/'verification.json').write_text(json.dumps(rec,indent=1)); print({k:v for k,v in rec.items() if k!='scores'})

if __name__=='__main__':main(*sys.argv[1:])
