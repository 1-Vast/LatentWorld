"""Re-score deployment heads from full held-out predictions and measured raw-array endpoints."""
import json,sys
from pathlib import Path
import numpy as np
def main(archive,folder):
    d=Path(folder);p=np.load(d/'deployment_predictions.npz');ww=np.load(d/'deployment_weights.npz');task=np.load(d/'weights.npz');out=json.loads((d/'deployment.json').read_text());errors=[];foldchecks=0
    with np.load(archive) as f:
        y=f['target_x'];valid=f['target_valid'];group=f['group_id'];split=f['split']
        for c,rec in out['results'].items():
            allw=p[c+'_pairs'];sub=allw[split[allw[:,0]]=='test'];g=group[sub[:,0]];train=allw[split[allw[:,0]]=='train']
            for culture in np.unique(group[train[:,0]]):
                first=ww[f'{c}_{culture}_first_rows'];sec=ww[f'{c}_{culture}_reader_rows']
                assert (split[first]=='train').all() and (split[sec]=='train').all() and not (group[first]==culture).any() and not (group[sec]==culture).any()
                foldchecks+=1
            for method,head in rec.items():
                for taskname,r in head.items():
                    tru=np.stack([row[ok][:,task['task'+taskname]].mean(0) for row,ok in zip(y[sub[:,1]],valid[sub[:,1]])])
                    for typ,summary in r.items():
                        if typ in ('alpha','measured_edge_trained'):continue
                        if typ=='swap':
                            errs=[np.mean(np.linalg.norm(p[f'{c}_{method}_{taskname}_swap_{j}']-tru[j],axis=1)/np.sqrt(32)) for j in range(len(tru))]
                        else:
                            key=(f'{c}_{method}_on_{typ[3:]}_{taskname}' if typ.startswith('on_') else f"{c}_{method}_{taskname}_{'prediction' if typ=='score' else typ}")
                            errs=np.linalg.norm(p[key]-tru,axis=1)/np.sqrt(32)
                        by={u:np.array(errs)[g==u].mean() for u in set(g)}
                        errors.append(abs(np.mean(list(by.values()))-summary['mean']))
                        errors.extend(abs(v-summary['groups'][u]) for u,v in by.items())
    assert max(errors)<1e-9
    r={'checked_scores':len(errors),'max_abs_delta':max(errors),'oof_training_group_masks':foldchecks};(d/'deployment_verify.json').write_text(json.dumps(r));print(r)
if __name__=='__main__':main(*sys.argv[1:])
