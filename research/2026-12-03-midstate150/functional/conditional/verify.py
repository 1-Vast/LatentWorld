import json
from pathlib import Path

import numpy as np


def run():
    results=json.loads(Path("result.json").read_text())
    arrays=np.load("predictions.npz")
    diffs=[]; gain_cultures={}
    for case,res in results["cases"].items():
        counts=[]
        for row in res["records"]:
            key=f"{case}_{row['seed']}"
            truth=arrays[key+"_truth"].reshape(18,8,4).mean(axis=2)
            for name,m in row["metrics"].items():
                a=arrays[key+"_"+name].reshape(18,8,4,2)
                contrast=(a[:,:,:,1]-a[:,:,:,0]).mean(axis=2)
                err=contrast-truth
                diffs.extend([abs(np.sqrt((err**2).mean())-m["true_unit_rmse"]),
                    abs(np.sqrt((err.mean(axis=1)**2).mean())-m["true_culture_rmse"])])
            if row["new_rank"]!=row["old_rank"]:
                assert row["old_rank"]==0 and row["new_rank"]==1
                mse=np.array(row["check"]["mse_by_fold"])
                outside=(mse[:,2]<mse[:,0])&(mse[:,2]<mse[:,1])
                assert outside.sum()>=3
                assert 1-mse[:,2].mean()/mse[:,0].mean()>=.02
                assert 1-mse[:,2].mean()/mse[:,1].mean()>=.01
                assert mse[:,2].mean()<mse[:,3].mean()
            elif row["old_rank"]>0:
                assert np.array_equal(arrays[key+"_old"],arrays[key+"_new"])
            new=arrays[key+"_new"].reshape(18,8,4,2);old=arrays[key+"_old"].reshape(18,8,4,2)
            def errs(q):
                delta=(q[:,:,:,1]-q[:,:,:,0]).mean(2)-truth
                return (delta**2).mean(1)
            counts.append(int((errs(new)<errs(old)-1e-12).sum()))
        gain_cultures[case]=counts
    assert max(diffs)<1e-12
    out=dict(checked=len(diffs),max_difference=max(diffs),test_cultures_improved_per_seed=gain_cultures)
    Path("verification.json").write_text(json.dumps(out,indent=2))
    print(out)


if __name__=="__main__":run()
