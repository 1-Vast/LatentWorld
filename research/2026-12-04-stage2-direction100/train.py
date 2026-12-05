"""Optimize the measured-state direction on the two historical cohorts and lock the path."""
from pathlib import Path
import os,pickle,sys,hashlib
import numpy as np
from direction import *
OLD=Path('/root/autodl-tmp/lcw_stage2_amplitude50_20261204')
def history():
    before=os.getcwd();sys.path.insert(0,str(OLD))
    from data import historical,ewing
    bus,train,_,_=historical()
    try:
        os.chdir(OLD)
        e,_=ewing()
    finally:os.chdir(before)
    return [pack([(bus.ids[i],bus.prefix[i],bus.start[i],bus.middle[i],bus.y[i]) for i in train],bus.acts,'Busch'),
            pack(list(zip(e.ids,e.prefix,e.start,e.middle,e.y)),e.acts,'A673')]
def baseline_sha(folds):
    h=hashlib.sha256()
    for f in folds:
        h.update(np.ascontiguousarray(f.b,dtype='<f8').tobytes())
        h.update(np.stack((f.i,f.j)).tobytes())
    return h.hexdigest()
def weights(rows):
    from collections import Counter
    pair=Counter(rows);ns=Counter(g for g,c in pair)
    return np.array([1/(len(ns)*ns[g]*pair[g,c]) for g,c in rows])
class Dev:
    def __init__(self,d):
        self.f=design(d);self.d=d;self.ref=baseline_sha(self.f)
        self.rows=[row for f in self.f for row in f.rows]
        self.b=np.concatenate([f.b for f in self.f]);self.y=np.concatenate([f.y for f in self.f])
        self.sc=np.concatenate([np.full(len(f.i),f.scale) for f in self.f])
        self.w=weights(self.rows);assert np.isclose(sum(self.w),1)
        self.own=np.zeros_like(self.b);self.swap=self.own.copy()
    def propose(self,j):
        raw=[f.candidate(j) for f in self.f]
        self.p,self.q=[np.concatenate(v) for v in zip(*raw)]
    def mix(self,w):
        return (1-w)*self.own+w*self.p,(1-w)*self.swap+w*self.q
    def metrics(self,w):
        p,q=self.mix(w);a=loss(self.y,self.b+p)/self.sc;sw=loss(self.y,self.b+q)/self.sc
        mse=(center(self.y-self.b-p)**2).mean(1)/self.sc**2
        return np.array([self.w@a,self.w@(a-sw),self.w@mse])
def run():
    out=Path('out');out.mkdir(exist_ok=True)
    sets=[Dev(d) for d in history()];log=[];path=[]
    for j,spec in enumerate(catalog()):
        for s in sets:s.propose(j)
        def score(w):return np.mean([s.metrics(w) for s in sets],axis=0)
        tests=[(w,score(w)) for w in [0.,.125,.25,.5,1.]]
        w,after=min(tests,key=lambda z:tuple(z[1].round(11))+(z[0],))
        before=tests[0][1]
        log.append(dict(round=j+1,parameters=spec,step=w,before=before.tolist(),after=after.tolist(),
                        scores={str(t):v.tolist() for t,v in tests}))
        path.append(w)
        for s in sets:s.own,s.swap=s.mix(w)
    result={}
    for s in sets:
        d=s.d
        assert s.ref==baseline_sha(s.f)
        np.savez_compressed(out/(d.name+'_development.npz'),b=s.b,y=s.y,own=s.own,swap=s.swap,rows=np.array(s.rows),scale=s.sc)
        with (out/(d.name+'_dev_weights.pkl')).open('wb') as f:pickle.dump([v.weights for v in s.f],f)
        result[d.name]=dict(origins=len(set(d.ids)),unique_menus=len(set(s.rows)),folds=len(s.f),base_sha=s.ref,
                            base=average(loss(s.y,s.b),s.rows),final=average(loss(s.y,s.b+s.own),s.rows),swapped=average(loss(s.y,s.b+s.swap),s.rows))
    dump('direction_lock.json',dict(studies=result,history=log,path=path,active=sum(w!=0 for w in path),
                                    protocol=sha('PROTOCOL.md'),scripts={n:sha(n) for n in ['direction.py','train.py','panels.py']}))
    print('LOCK',sha('direction_lock.json'),result,flush=True)
if __name__=='__main__':run()

