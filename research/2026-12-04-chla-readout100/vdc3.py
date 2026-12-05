"""Exploratory exact, whole-lineage permutation test for the recurring VDC3 drug pair."""
from itertools import combinations,permutations
import numpy as np
from direction import dump
from run_readout import panels
def main():
    d,reps,_=panels('CHLA9');ix=np.flatnonzero(d.stage=='vdc3');a,b=[d.acts.index(n) for n in ['PFI-4','FX-11']]
    assert len(ix)==7
    target=d.y[ix,a]-d.y[ix,b];ys=np.stack([target[list(p)] for p in permutations(range(7))]);ii,jj=np.array(list(combinations(range(7),2))).T
    nr=(ys[:,ii]*ys[:,jj]<0).sum(1);assert np.all(nr==nr[0])
    result={}
    actions=np.argmax(reps[ix],axis=1)
    stable=(actions==actions[:,[0]]).all(axis=1)
    fixed=(stable[ii]&stable[jj]&((actions[ii,0]==a)&(actions[jj,0]==b)|(actions[ii,0]==b)&(actions[jj,0]==a)))
    assert fixed.sum()==8
    for kind in ['common','start','mid','delta']:
        preds=[];wrongs=[]
        for i,j in zip(ii,jj):
            test=np.array([i,j]);tr=np.setdiff1d(np.arange(7),test)
            R=d.mid[ix]-d.start[ix];X=dict(common=d.start[ix],start=d.start[ix],mid=d.mid[ix],delta=R)[kind]
            cols=np.argsort(-X[tr].var(0),kind='stable')[:128];x=X[:,cols];den=np.maximum(x[tr].std(0),.2)
            x=(x-x[tr].mean(0))/den;q=x[test];wrong=q[::-1]
            if kind=='mid':wrong=(d.start[ix[test]][:,cols]+R[test[::-1]][:,cols]-d.mid[ix[tr]][:,cols].mean(0))/den
            if kind=='start':wrong=q
            ker=x[tr]@x[tr].T;alpha=np.linalg.solve(ker+np.eye(5)*max(np.trace(ker)/5,1e-7),np.eye(5))
            sign=ys[:,tr];centered=sign-sign.mean(1,keepdims=True)
            def score(q):
                corr=(centered@alpha)@(x[tr]@q.T)
                return sign.mean(1,keepdims=True)+corr*(kind!='common')
            preds.append(score(q));wrongs.append(score(wrong))
        for name,p in [(kind,preds),(kind+'_swap',wrongs)]:
            v,w=np.stack(p,axis=1).transpose(2,0,1)
            mask=ys[:,ii]*ys[:,jj]<0
            both=(v*ys[:,ii]>0)&(w*ys[:,jj]>0)
            count=(both&mask).sum(1)
            orientation=(((v-w)*(ys[:,ii]-ys[:,jj])>1e-12)&mask).sum(1)
            result[name]=dict(strict=int(count[0]),orientation=int(orientation[0]),denominator=int(nr[0]),eight_strict=int(both[0,fixed].sum()),
                exact_strict_p=float((count>=count[0]).mean()),exact_orientation_p=float((orientation>=orientation[0]).mean()))
    dump('vdc3.json',dict(actions=[d.acts[a],d.acts[b]],n=7,permutations=len(ys),
          measured_margins={str(g):float(t) for g,t in zip(d.ids[ix],target)},results=result))
if __name__=='__main__':main()

