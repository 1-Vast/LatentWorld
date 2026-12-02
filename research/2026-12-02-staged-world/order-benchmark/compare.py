"""Read hash-pinned author tables and evaluate published historical orders in aggregate."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
ROOT = "https://data.mendeley.com/public-api/datasets/wgybvcvjwf"
RAW = "https://raw.githubusercontent.com/skoplev/d-chain/72b2445786daa13c3df41aa4b2312b84a7f79266/data/viability_data.csv"
HASHES = ["b47d22cf16c5522ec718dd3d374c222c68a0cb0df91d2d5b979da1e7eb5a6046","6d534e0d4edbc2de5c3966dd86cfb442f1c8242d0b5e64eb2b16ac49a165158c",
          "cf93179edfbd89f827935f54b1b48f332521eea7221e3b151cd3b2891f2575e0","3ee4c4c5145ae21945a0f86d044ae8383b457d704daf704f6453e99a3baf4a3e","1b62f418a6140348bc7e476bdb0ebba9256a0a5552017cdd841585e1454f0428"]


def resource(pair):
    url,checksum = pair
    r = requests.get(url,timeout=45)
    r.raise_for_status()
    assert sha256(r.content).hexdigest()==checksum
    return pd.read_csv(BytesIO(r.content),keep_default_na=False)


def agreement(diff,pred):
    assert not np.any(diff==0)
    return float(np.mean((np.sign(diff)*np.sign(pred)+1)/2))


def wells(raw):
    both = raw[raw.Experiment=="AB"]
    retention = raw[raw.Experiment=="A0"].groupby("Compound").RelCount.mean()
    single = raw[raw.Experiment=="A"].groupby(["Compound","Concentration"]).RelCount.mean()
    common = raw[raw.Experiment=="A0"].Concentration.unique()
    assert len(common)==1
    pair = sorted(both.Compound.unique())
    assert len(pair)==2
    output = {}
    for concentration,rows in both.groupby("Concentration"):
        observed = [rows[rows.Pretreatment==entry].RelCount.to_numpy() for entry in pair]
        assert all(len(v)==3 for v in observed)
        diff = observed[0].mean()-observed[1].mean()
        # Each direction used different plates. All nine comparisons assess descriptive separation.
        votes = observed[0][:,None]-observed[1]
        # Each prediction leaves out its own measured value in both directions.
        repeats = [(np.delete(observed[0],i).mean()-np.delete(observed[1],j).mean(),
                    observed[0][i]-observed[1][j]) for i in range(3) for j in range(3)]
        q = dict(direction_means=[v.mean() for v in observed],absolute_difference=abs(diff),
                 between_plate_direction_agreement=float(np.mean(np.sign(votes)==np.sign(diff))),
                 two_plates_predict_third=float(np.mean([np.sign(v)==np.sign(t) for v,t in repeats])),
                 swapped_two_plates_predict_third=float(np.mean([-np.sign(v)==np.sign(t) for v,t in repeats])),
                 equal_prediction=.5,iso_component_dose=bool(concentration==common[0]))
        if all(single[drug].index.min()<=concentration<=single[drug].index.max() for drug in pair):
            refs = []
            for first,second in (pair,pair[::-1]):
                curve=single[second].sort_index()
                effect=np.interp(np.log(concentration),np.log(curve.index),curve)
                refs.append((retention[first],effect))
            for mode in ("add","product"):
                pred = np.array([v+w-1 if mode=="add" else v*w for v,w in refs])
                q[mode]=dict(order_accuracy=agreement(np.array([diff]),np.array([pred[0]-pred[1]])),
                             mean_endpoint_rmse=float(np.sqrt(np.mean((np.array([v.mean() for v in observed])-pred)**2))))
        output[str(concentration)] = q
    return dict(total=len(raw),counts=raw.Experiment.value_counts().to_dict(),unordered_pairs=1,
                matched_dose=float(common[0]),dose_diagnostics=output,
                distinct_runs_by_direction=[int(both[both.Pretreatment==d].Run.nunique()) for d in pair],
                same_run_for_both=bool(set(both[both.Pretreatment==pair[0]].Run)&set(both[both.Pretreatment==pair[1]].Run)))


def matrix(df, retest):
    source, target = "first_compound","second_compound"
    j = df.merge(retest,on=[source,target],validate="one_to_one")
    overlap = np.abs(j.synergy_measure-j.synergy_mean)
    assert len(j)==len(retest)
    names = sorted(set(df[source])|set(df[target]))
    index = {v:i for i,v in enumerate(names)}
    m = df.pivot(index=source,columns=target,values="synergy_measure").reindex(index=names,columns=names).to_numpy()
    ii,jj = np.triu_indices(len(names),1)
    ok = np.isfinite(m[ii,jj])&np.isfinite(m[jj,ii])
    ii,jj = ii[ok],jj[ok]
    fold=np.array([int.from_bytes(sha256((names[i]+"|"+names[j]).encode()).digest()[:8],"big")%5 for i,j in zip(ii,jj)])
    D=np.eye(len(names))
    diff=m[ii,jj]-m[jj,ii]
    predicted=np.zeros(len(ii))
    endpoint_rmse = []
    rna_null = []
    for k in range(5):
        tr,te=fold!=k,fold==k
        a,b = np.r_[ii[tr],jj[tr]],np.r_[jj[tr],ii[tr]]
        x,y = np.c_[D[a],D[b]],m[a,b]
        x-=x.mean(0)
        w=np.linalg.solve(x.T@x+np.eye(x.shape[1]),x.T@(y-y.mean()))
        offset=y.mean()-np.c_[D[a],D[b]].mean(0)@w
        forward,reverse=(np.c_[D[a],D[b]]@w+offset for a,b in ((ii[te],jj[te]),(jj[te],ii[te])))
        predicted[te]=forward-reverse
        endpoint_rmse.extend(np.r_[m[ii[te],jj[te]]-forward,m[jj[te],ii[te]]-reverse])
        rna_null.extend(np.r_[m[ii[te],jj[te]],m[jj[te],ii[te]]]-y.mean())
    stats={}
    for label,subset in (("non_tied",diff!=0),("abs_difference_gt_0.05",abs(diff)>.05)):
        stats[label]=dict(n=int(subset.sum()),forward=agreement(diff[subset],predicted[subset]),
                          swapped=agreement(diff[subset],-predicted[subset]),equal=.5,
                          per_fold=[agreement(diff[subset&(fold==k)],predicted[subset&(fold==k)]) for k in range(5)])
    return dict(ordered=len(df),chemicals=len(names),complete_unordered=len(ii),exactly_tied=int((diff==0).sum()),
                folds=np.bincount(fold).tolist(),posterior_direction=stats,endpoint_rmse=float(np.mean(np.square(endpoint_rmse))**.5),
                intercept_rmse=float(np.mean(np.square(rna_null))**.5),retest_overlap=len(j),
                retest_max_abs_score_delta=float(overlap.max()),n_retest_agree_to_1e_8=int((overlap<1e-8).sum()))


def main():
    files=requests.get(ROOT+"/files",params={"folder_id":"root","version":7},timeout=30).json()
    assert [x["filename"] for x in files]==[f"Data Table {i}.csv" for i in range(1,6)]
    assert [x["content_details"]["sha256_hash"] for x in files]==HASHES
    inputs=[(x["content_details"]["download_url"],h) for x,h in zip(files,HASHES)]
    inputs.append((RAW,"dec60c26989e788556857e514a1462590af22bad98d7a36b6b0b3a51ff5ac68c"))
    with ThreadPoolExecutor(6) as ex:
        a,p,other,ra,rp,raw=ex.map(resource,inputs)
    scores={name:matrix(d,rt) for name,d,rt in (("A375",a,ra),("PANC1",p,rp))}
    scores["raw_count_example"]=wells(raw)
    panel=np.load(HERE.parent/"drug/panel.npz")
    chem=json.loads((HERE.parent/"drug/chemistry.json").read_text(encoding="utf8"))
    aliases={v.strip().casefold() for row in chem for v in [row["sciplex"],*row["prism_names"]]}
    historical=set(a.first_compound.str.casefold())|set(a.second_compound.str.casefold())
    scores["2A_overlap"]=dict(chemicals_with_exact_casefolded_label=len(aliases&historical),
                             panel_cell_lines=sorted(set(panel["labels"][:,0])),cell_line_overlap=0,
                             posterior_supplement_third_table_rows=len(other))
    (HERE/"scores.json").write_text(json.dumps(scores,indent=2,allow_nan=False)+"\n",encoding="utf8")
    receipt={str(i+1):{"url":url,"sha256":h,"rows":len(d),"columns":list(d.columns)}
             for i,((url,h),d) in enumerate(zip(inputs,[a,p,other,ra,rp,raw]))}
    (HERE/"sources.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
