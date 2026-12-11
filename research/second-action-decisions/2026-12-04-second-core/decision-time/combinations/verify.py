"""Re-score frozen arrays and change protected outcomes before an open-loop replay."""
from pathlib import Path
import json
import numpy as np
import combinations as c
import transport as t
import function as f


def run():
    D,genes,_=c.load()
    keys=[(l,p) for l in c.LINES for p in c.PAIRS]
    errors=[];leaks=[];orient=[]
    results=json.loads(Path("results.json").read_text())["scores"]
    transported=json.loads(Path("transport.json").read_text())
    main=np.load("combination-predictions.npz")
    future=np.load("transport-predictions.npz")
    for axis,scheme,short in ((0,"unseen line","line"),(1,"unseen pair","pair")):
        for k in keys:
            tr=[j for j in keys if j[axis]!=k[axis]]
            changed=dict(D)
            for j in keys:
                if j not in tr:changed[j]=np.full_like(D[j],57.)
            name=":".join(k)
            for m,entry in results[scheme].items():
                arr=main[scheme+"/"+name+"/"+m]
                rr=np.atleast_2d(arr)-D[k][-1]
                score=np.linalg.norm(rr,axis=1).mean()/np.sqrt(len(genes))
                errors.append(abs(score-entry["by_condition"][name]))
            for mode,panels in transported.items():
                x=t.cutoff(D,mode)
                rep=dict(changed)
                if mode!="parallel library":
                    for j in D:
                        if len(j[1])==1:
                            rep[j]=D[j].copy();rep[j][-1]=88.
                rep=t.cutoff(rep,mode)
                base,_=c.inputs(x,k)
                features=c.inputs(rep,k)
                for m,entry in panels[short].items():
                    arr=np.atleast_2d(future[mode+"/"+short+"/"+name+"/"+m])
                    rr=np.linalg.norm(arr-D[k][-1],axis=1)/np.sqrt(len(genes))
                    errors.append(abs(rr.mean()-entry["by_condition"][name]))
                after,_,own=t.model(rep,tr,k,False,True)
                target=future[mode+"/"+short+"/"+name+"/predicted transport"]
                leaks.append(float(np.max(abs(after-target))))
                a=np.stack([x[k[0],j][-2] for j in k[1]],axis=1)
                b=np.stack([x[k[0],j][-1] for j in k[1]],axis=1)
                reg=.02*np.sum(a**2)
                linear=np.linalg.solve(a.T@a+reg*np.eye(2),a.T@own)
                axis_effect=b@linear
                orient.append(np.max(abs(t.parts(x,k,own,True)[:,0]-axis_effect)))
    fun,_=f.measured();panel=json.loads(Path("function.json").read_text())["results"]
    decisions=0
    with np.load("function-predictions.npz") as z:
        for label in z.files:
            mode,line,spec=label.split("/",2);pred=z[label]
            synergy=spec.startswith("excess/")
            names=panel[mode][line]
            if synergy:names=names["excess_over_Bliss_menu"]
            name=spec.split("/")[-1]
            gt=np.array([fun[line,k][2 if synergy else 0] for k in c.PAIRS])
            select=np.isclose(pred,max(pred),rtol=0,atol=1e-10)
            errors.append(abs((max(gt)-gt[select].mean())-names[name]["regret"]))
            decisions+=1
    info=dict(recomputed_scores=len(errors),functional_menus_across_methods=decisions,max_score_error=max(errors),
              label_interventions=len(leaks),max_protected_label_effect=max(leaks),max_direct_projection_difference=max(orient))
    assert max(errors+leaks+orient)<1e-9
    Path("verification.json").write_text(json.dumps(info,indent=2))
    print(info)


if __name__=="__main__":run()
