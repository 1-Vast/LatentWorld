"""Keep a recipient's initial state when exchanging another culture's first-step displacement."""
import json

import numpy as np

from state import DATA, load

def main():
    states = np.load('states.npz')
    weights = np.load('weights.npz')
    score = json.load(open('results.json'))
    a = load(DATA, states['genes'], np.r_[states['Agenes'], states['Bgenes']])
    preds = np.load('predictions.npz')
    full = {}
    output = {}
    for key, task in score.items():
        c,ds,ks,panel = key.split('_')
        k = int(ks[1:])
        prefix = c+'_'+ds+'_'
        paths = states[prefix+'paths']
        i, m, j = (paths[:,s] for s in [0,k,-1])
        held = np.flatnonzero(a['split'][i] == 'test')
        group = a['group_id'][i][held]
        t, tm = a['source_time_hours'][i], a['source_time_hours'][m]
        end = a['source_time_hours'][j] + a['elapsed_hours'][j]
        cond = np.c_[np.ones(len(i)), np.log1p(t/24), np.log1p((tm-t)/24), np.log1p((end-tm)/24)]
        orig = a['source'][i]
        y = a['response'][j, :32 if panel=='main32' else None]
        if panel=='query32':
            y = y[:,32:]
        result = {}
        for head, mid in [('F',states[prefix+str(k)+'_F']), ('D',a['source'][m])]:
            norm=weights[key+'_'+head+'_norm']
            coef=weights[key+'_'+head]
            def read(row,z):
                n=len(z)
                h=(orig[row]-norm[0,0])/norm[0,1]/np.sqrt(160)
                design=np.column_stack([np.tile(cond[row],(n,1)),np.tile(h,(n,1)),(z-norm[1,0])/norm[1,1]/np.sqrt(160)])
                return design@coef
            own=[]
            errors=[]
            for pos,row in enumerate(held):
                eligible=preds[key+f'_partners_{pos}']
                actual=read(row,mid[[row]])
                own.append(actual[0])
                pred=read(row,orig[row]+mid[eligible]-orig[eligible])
                full[key+'_'+head+'_swap_'+str(pos)]=pred
                errors.append(((pred-y[row])**2).mean(1).mean())
            np.testing.assert_allclose(own,preds[key+'_'+head],atol=1e-12)
            by={g:float(np.mean(np.array(errors)[group==g])) for g in np.unique(group)}
            result[head]={'mean_displacement_swap_mse':float(np.mean(list(by.values()))),'by_group':by,'own_mse':task['scores'][head]['mse'],'reference_mse':task['scores'][head+'_on_ref']['mse']}
        output[key]=result
    np.savez_compressed('displacement_predictions.npz',**full)
    with open('displacement.json','w') as f:json.dump(output,f,indent=1)


if __name__=='__main__':
    main()
