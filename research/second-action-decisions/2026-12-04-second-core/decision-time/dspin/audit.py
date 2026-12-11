"""Independent cell counting, prediction scoring, and sensitivity to replicate anchors."""
import itertools
import json
from pathlib import Path
from collections import Counter
import numpy as np
import openpyxl
from grid import predict, simplex


def main():
    metadata=json.loads(Path("metadata.json").read_text())
    reported=json.loads(Path("results.json").read_text())
    cells=json.loads(Path("obs.json").read_text())
    sheet=openpyxl.load_workbook("fig7.xlsx",read_only=True,data_only=True)["Phase diagram response vectors"]
    author_samples={v[0] for v in list(sheet.values)[1:]}
    assert author_samples==set(cells["sample_batch"])
    review={"sample_id_set_matches_public_model":len(author_samples),"rechecked_tv":0,"max_diff":0.,
            "grids":{}}
    encodes=lambda n:str(int(n)) if n==int(n) else str(n).replace(".","p")
    for tag,names,batch in [("Dasa",("Dasatinib","Halcinonide"),"COMB-DOS1"),
                            ("Moto",("Motolimod","Tacrolimus"),"COMB-DOS2")]:
        dose_1,dose_2=metadata[tag]["levels_nM"]
        counts_by_sample=Counter(zip(cells["sample_batch"],cells["cell_type_fullname_mapped"]))
        samples=[a for a in sorted(author_samples) if a.endswith(batch)]
        labels=metadata[tag]["fine"]
        p=np.zeros((len(dose_1),len(dose_2),len(labels)),int)
        for i,a in enumerate(dose_1):
            for j,b in enumerate(dose_2):
                stem=f"{names[0]}_{encodes(a)}_{names[1]}_{encodes(b)}_CD3"
                keys=[s for s in samples if s.startswith(stem+"_") or
                      ((i,j)==(0,0) and s.startswith("CONTROL_CD3_"))]
                assert keys
                p[i,j]=np.array([[counts_by_sample[s,l] for l in labels] for s in keys]).sum(0)
        archive=np.load(f"{tag}_fine-predictions.npz")
        assert np.array_equal(p,archive["counts"])
        u,v=np.indices(p.shape[:2])
        test=(u>0)&(v>0)
        for a,b in [(len(dose_1)-1,len(dose_2)-1),(2,4),(3,2)]:
            test[a,b]=False
        prob=p/p.sum(-1,keepdims=True)
        for budget in (0,1,3):
            for key,expected in reported[tag+"_fine"][str(budget)]["sets"]["common"]["methods"].items():
                observed=np.mean([sum(abs(prob[i,j]-archive[f"b{budget}_{key}"][i,j]))/2
                                  for i,j in zip(*np.where(test))])
                review["max_diff"]=max(review["max_diff"],abs(expected[0]-observed))
                review["rechecked_tv"]+=1
        base=prob[:,0,None]+prob[None,0]-prob[0,0]
        delta=prob[-1,-1]-base[-1,-1]
        strengths=[]
        for axis in (prob[:,0],prob[0]):
            d=axis[-1]-axis[0]
            strengths.append(np.clip((axis-axis[0])@d/(d@d),0,1))
        def loss(wa,wb):
            value=simplex(base+np.outer(wa,wb)[...,None]*delta)
            return float(np.mean(abs(value[test]-prob[test]).sum(-1)*.5))
        losses=[]
        for a in itertools.permutations(strengths[0][1:-1]):
            for b in itertools.permutations(strengths[1][1:-1]):
                losses.append(loss([0,*a,1],[0,*b,1]))
        actual=loss(*strengths)
        reps=[]
        for s in keys:  # keys above at maximal dosage of both agents
            anchor=np.array([counts_by_sample[s,l] for l in labels])
            single=p.copy()
            single[-1,-1]=anchor
            preds=predict(single,[(len(dose_1)-1,len(dose_2)-1)])
            reps.append({"sample":s,"cells":int(anchor.sum()),
                         "tv":{key:float(.5*abs(val[test]-prob[test]).sum(-1).mean()) for key,val in preds.items()}})
        review["grids"][tag]={"anchor_alternatives":reps,"exact_dose_axis_shuffles":len(losses),
          "shuffled_tv_median":float(np.median(losses)),
          "identity_tv":actual,"no_worse_than_identity":int((np.array(losses)<=actual+1e-12).sum())}
    Path("audit.json").write_text(json.dumps(review,indent=2))


if __name__=="__main__":
    main()
