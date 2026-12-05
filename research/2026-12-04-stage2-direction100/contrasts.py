"""After the primary test, fit a within-stage difference-of-differences estimator using training origins only."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import pickle
import numpy as np
from direction import *
from test_measured import row_records
OPTIONS=['zero','frozen','pair_weak','pair_strong','pair_strong_half']
def options(d,r,f,path):
    old,wrong=blend(f,path);out={'zero':(f.b,f.b),'frozen':(old,wrong)}
    z,query=f.z[3];n,k=d.y.shape;dim=z.shape[1]
    A=[];targets=[];tr=f.tr
    for i,j in combinations(range(len(tr)),2):
        g,h=tr[i],tr[j]
        if d.stage[g]!=d.stage[h] or d.ids[g]==d.ids[h]:continue
        contenders=set(np.argsort(f.B[g])[-2:])
        for idx in [g,h]:
            contenders.update(np.argsort(d.y[idx])[-2:])
            contenders.update(r[idx].argmax(0).tolist())
        pairs=list(combinations(sorted(contenders),2));normal=np.sqrt(len(pairs))
        for a,b in pairs:
            v=(r[g,a]-r[g,b])-(r[h,a]-r[h,b]);y=v.mean()
            # Technical agreement moderates each training comparison continuously.
            weight=1/(normal*np.sqrt(1+v.var(ddof=1)/(3*f.scale**2)))
            xx=np.zeros((dim,k));xx[:,a]=z[i]-z[j];xx[:,b]=-xx[:,a]
            A.append(xx.ravel()*weight);targets.append(y*weight)
    if A:
        A=np.array(A);t=np.array(targets);cov=A.T@A;rhs=A.T@t;s=max(np.trace(cov)/len(cov),1e-8)
    else:cov=np.zeros((dim*k,dim*k));rhs=np.zeros(dim*k);s=1.
    for name,reg in [('pair_weak',1.),('pair_strong',16.)]:
        w=np.linalg.solve(cov+s*reg*np.eye(dim*k),rhs).reshape(dim,k)
        pred=query@w;p,q=np.split(pred,2)
        out[name]=f.b+p,f.b+q;f.weights[name]=w
    p,q=out['pair_strong'];out['pair_strong_half']=((p+f.b)*.5,(q+f.b)*.5)
    return out
def subpanel(d,cut):
    return pack([(d.ids[i],d.stage[i],d.start[i],d.mid[i],d.y[i]) for i in cut],d.acts,d.name)
def run():
    path=json.loads(Path('direction_lock.json').read_text())['path']
    e=pickle.load(open('raw/chla.pkl','rb'));rows,r=row_records(e,'low');d=pack(rows,e.acts['low'],'CHLA9_low')
    results=defaultdict(list);keys=[];indices=[];models=[];choices=[]
    for f in design(d):
        sd=subpanel(d,f.tr);sr=r[f.tr]
        inner=defaultdict(list);ig=[]
        for fold in design(sd):
            preds=options(sd,sr,fold,path);ig+=fold.rows
            for key in OPTIONS:inner[key].extend(loss(fold.y,preds[key][0]))
        values={k:average(inner[k],ig) if ig else 0. for k in OPTIONS}
        win=min(OPTIONS,key=lambda k:round(values[k],10))
        outer=options(d,r,f,path);choices.append(dict(hold=sorted(set(d.ids[f.i])),choice=win,training_scores=values))
        t={k:v[0] for k,v in outer.items()};t.update(selected=outer[win][0],selected_swap=outer[win][1],direct=f.direct,direct_full=f.direct2,y=f.y)
        for key,v in t.items():results[key].append(v)
        models.append(f.weights);keys+=f.rows;indices.extend(f.i.tolist())
    arr={k:np.concatenate(v) for k,v in results.items()};np.savez_compressed('out/local_pairs.npz',**arr,rows=np.array(keys),indices=indices)
    with open('out/local_pairs_weights.pkl','wb') as f:pickle.dump(models,f)
    metrics={k:average(loss(arr['y'],p),keys) for k,p in arr.items() if k!='y'}
    per={k:report(loss(arr['y'],arr[k]),keys) for k in metrics}
    reps={k:[average(loss(r[indices,:,a],arr[k]),keys) for a in range(3)] for k in metrics}
    dump('local_pairs.json',dict(metrics=metrics,origin_regrets=per,replicates=reps,outer_selections=choices,
                                  followup=sha('FOLLOWUP.md'),n_outer=len(choices)))
    print(metrics,flush=True)
if __name__=='__main__':run()

