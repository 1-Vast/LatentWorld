"""Post-hoc fixed nominal-budget control. 50 ridge coefficients and intercept = 51, matching both heads together."""
import numpy as np, csv,json
from pathlib import Path
from functional import unpack,one,ridge,scores
def features(r):
    t,h,u,g,a,b,_=r; t,h,u,g=t/3,h/10,u/3,g/10
    order=np.kron(one(a),one(b))
    return np.r_[np.kron(order,[1,t,h,u,g,np.sqrt(h),np.sqrt(g),t*h,u*g,t*u,h*g,t*g]),t*t,u*u]
def run():
    mid,rs=unpack();scoreset={}; store=[]
    for fold in mid:
        tr=[r for r in rs if r[:2]!=fold]
        model=ridge([features(r) for r in tr],[r[-1] for r in tr])
        for r in rs:
            if r[:2]==fold:
                p=model(features(r)); scoreset[r[:6]]=np.asarray((r[-1],p));store.append([*r,p])
    times=sorted({k[:4] for k in scoreset})
    s=lambda pairs:scores(*np.array([scoreset[a]-scoreset[b] for a,b in pairs]).T)
    out={'nominal_coefficients_with_intercept':51,'primary_equal_duration_reverse':s([(t+tuple('AB'),t+tuple('BA')) for t in times if t[0]==t[2]]),'second_choice':s([(t+(a,'A'),t+(a,'B')) for t in times for a in 'AB']),'endpoint':scores(*np.array(list(scoreset.values())).T)}
    Path('matched.json').write_text(json.dumps(out,indent=2));print(out)
    with open('matched_predictions.csv','w') as f:
        w=csv.writer(f);w.writerow(['t1','r1','t2','r2','a','b','observed','predicted']);w.writerows(store)
if __name__=='__main__':run()
