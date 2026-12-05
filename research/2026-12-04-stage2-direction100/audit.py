"""Independent full-menu scorer and matched-lineage decision checks."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
import copy,json,pickle,hashlib
import numpy as np
from direction import Fold,blend,dump,pack
from test_measured import row_records

def score(y,p):
    chosen=np.flatnonzero(np.abs(p-p.max())<=1e-10)
    return float(y.max()-np.mean(y[chosen]))
def agg(v,ix):
    tables=defaultdict(lambda:defaultdict(list))
    for x,row in zip(v,ix):tables[row['line']][row['stage']].append(x)
    return np.mean([np.mean([np.mean(u) for u in stages.values()]) for stages in tables.values()])
def pairs(tag,acts):
    z=np.load('out/'+tag+'.npz');meta=json.load(open('out/'+tag+'_index.json'))
    pairblocks=defaultdict(list)
    for i,row in enumerate(meta):pairblocks[row['fold'],row['stage']].append(i)
    per=[];held=defaultdict(list);disc=Counter();stable=[]
    for (_,stage),ii in sorted(pairblocks.items()):
        assert len(ii)==2
        i,j=ii; assert meta[i]['line']==meta[j]['swapped'] and meta[j]['line']==meta[i]['swapped']
        rr=z['rep'][ii];winners=rr.argmax(1)
        unique=(np.isclose(rr,rr.max(1,keepdims=True),rtol=0,atol=1e-10).sum(1)==1)
        is_stable=bool(unique.all() and np.all(winners==winners[:,[0]]) and winners[0,0]!=winners[1,0])
        if is_stable:
            a,b=winners[:,0]
            arms={k:bool(np.argmax(z[k][i])==a and np.argmax(z[k][j])==b) for k in ['own','swapped','common','direct_full']}
            sign={k:float((z[k][i,a]-z[k][i,b])-(z[k][j,a]-z[k][j,b])) for k in arms}
            per.append(dict(stage=stage,ids=[meta[i]['line'],meta[j]['line']],best=[acts[a],acts[b]],both_picked=arms,
                            contrast=sign,observed_gap_each=(np.stack([rr[0,a]-rr[0,b],rr[1,b]-rr[1,a]])).tolist()))
        for t in range(3):
            two=np.delete(rr,t,axis=2);win=two.argmax(1)
            uq=(np.isclose(two,two.max(1,keepdims=True),atol=1e-10,rtol=0).sum(1)==1)
            if not(uq.all() and (win==win[:,[0]]).all() and win[0,0]!=win[1,0]):continue
            disc['discovered']+=1;ab=win[:,0]
            strict3=(np.isclose(rr[:,:,t],rr[:,:,t].max(1,keepdims=True),atol=1e-10,rtol=0).sum(1)==1)
            disc['both_confirmed']+=int((np.argmax(rr[:,:,t],axis=1)==ab).all() and strict3.all())
            for state,idx in enumerate(ii):
                for k in ['own','swapped','common','direct_full']:
                    held[k].append(score(rr[state,:,t],z[k][idx]))
    return dict(stable_pairs=per,rotations=dict(disc),third_rep_mean_pair_weight={k:float(np.mean(v)) for k,v in held.items()},
                both_correct={k:sum(x['both_picked'][k] for x in per) for k in ['own','swapped','common','direct_full']},
                correct_contrast_sign={k:sum(x['contrast'][k]>1e-10 for x in per) for k in ['own','swapped','common','direct_full']})
def integrity(d,path):
    from direction import design
    folds=design(d);whole=[];poison=0.;base_error=0.
    for f in folds:
        pairs=list(zip(f.i,f.j));alt=copy.copy(d);alt.y=d.y.copy()
        held=np.setdiff1d(np.arange(len(d.y)),f.tr)
        alt.y[held]=np.random.default_rng(4121).normal(size=alt.y[held].shape)*1e5
        new=Fold(alt,f.tr,pairs)
        for p,q in zip([f.b,f.direct,f.direct2,*blend(f,path)],[new.b,new.direct,new.direct2,*blend(new,path)]):
            poison=max(poison,float(np.max(abs(p-q))))
        for k,i in enumerate(f.i):
            ref=d.y[f.tr[d.stage[f.tr]==d.stage[i]]].mean(0)
            base_error=max(base_error,float(np.max(abs(ref-f.b[k]))))
        alt=copy.copy(d);alt.mid=d.mid.copy();alt.mid[f.i]=d.mid[f.j]
        w,_=blend(Fold(alt,f.tr,pairs),path);whole.extend(w)
    return np.array(whole),poison,base_error
def main():
    panels=json.load(open('measured.json'))['panels']
    maxerr=0.;n=0
    for tag,p in panels.items():
        ix=json.load(open('out/'+tag+'_index.json'));z=np.load('out/'+tag+'.npz')
        for k,val in p['metrics'].items():
            raw=[score(y,x) for y,x in zip(z['y'],z[k])]
            maxerr=max(maxerr,abs(val-agg(raw,ix)));n+=len(raw)
    e=pickle.load(open('raw/chla.pkl','rb'));path=json.load(open('direction_lock.json'))['path']
    data={}
    for mode in ['high','low']:
        tag='CHLA9_'+mode;r,rep=row_records(e,mode);d=pack(r,e.acts[mode],tag)
        w,p,b=integrity(d,path);z=np.load('out/'+tag+'.npz');ix=json.load(open('out/'+tag+'_index.json'))
        summary=pairs(tag,d.acts)
        paired={(row['fold'],row['stage'],row['line']):i for i,row in enumerate(ix)}
        order=[paired[row['fold'],row['stage'],row['swapped']] for row in ix]
        direct=z['direct_full']
        summary['wrong_origin_direct']=float(agg([score(y,pred) for y,pred in zip(z['y'],direct[order])],ix))
        summary['direct_pick_unchanged']=float(np.mean(direct.argmax(1)==direct[order].argmax(1)))
        keep=[i for i,name in enumerate(d.acts) if name!='Na Thiosulfate']
        assert len(keep)==len(d.acts)-1
        summary['without_thiosulfate_fixed_scores']={k:float(agg([score(y[keep],pred[keep]) for y,pred in zip(z['y'],z[k])],ix)) for k in ['own','swapped','direct_full','common']}
        summary.update(whole_swap=float(agg([score(y,x) for y,x in zip(z['y'],w)],ix)),poison_error=p,baseline_error=b)
        data[tag]=summary;np.save('out/'+tag+'_whole.npy',w)
        assert p==0 and b<1e-12
    assert maxerr<1e-12
    dump('audit.json',dict(scores_checked=n,score_error=maxerr,challenge=data))
if __name__=='__main__':main()

