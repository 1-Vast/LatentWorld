"""Each proposal updates the previous selected ensemble. No outer labels enter selection."""
import hashlib,json
from pathlib import Path
import numpy as np
from belief import Belief, CANDIDATES, PENALTIES, error

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def main():
    panels=[]
    for arm in ("G-csf","M-csf"):
        z=np.load("panels/"+arm+".npz")
        tr=z["split"]=="train"; va=z["split"]=="dev"
        m=Belief({"rna":z["x"][tr]},z["y"][tr])
        q={"rna":z["x"][va]}; y=z["y"][va]
        base=error(m.common,y).mean()
        preds=[m.direct(q,p,True) for p in PENALTIES]
        panels.append((m,q,y,base,np.tile(m.common,(len(y),1)),[error(p,y).mean()/base for p in preds]))
    records=[];incumbent=1.;accept=[]
    for i,(rank,temp,step) in enumerate(CANDIDATES):
        proposals=[];scores=[]
        for m,q,y,base,old,_ in panels:
            # The proposed kernel alone is a normalized conditional distribution.
            mean=m.weights(q,len(y),[(rank,temp,1.)])@m.y
            pred=(1-step)*old+step*mean
            proposals.append(pred); scores.append(float(error(pred,y).mean()/base))
        score=np.mean(scores);keep=score<incumbent-1e-10
        records.append(dict(round=i+1,rank=rank,temperature=temp,mix=step,before=incumbent,
                            candidate=float(score),arms=scores,accepted=bool(keep)))
        if keep:
            incumbent=float(score);accept.append([rank,temp,step])
            panels=[(*p[:4],prediction,p[5]) for p,prediction in zip(panels,proposals)]
    ridge=np.mean([p[5] for p in panels],axis=0)
    lock=dict(candidates=len(records),accepted=accept,dev_score=incumbent,ridge=float(PENALTIES[np.argmin(ridge)]),
              ridge_development=ridge.tolist(),protocol=digest("PROTOCOL.md"),code={p:digest(p) for p in ("belief.py","develop.py","prepare.py","confirm.py")})
    Path("rounds.json").write_text(json.dumps(records,indent=2))
    Path("lock.json").write_text(json.dumps(lock,indent=2))
    print("accepted",len(accept),"development",incumbent,"lock",digest("lock.json"))
if __name__=="__main__":main()

