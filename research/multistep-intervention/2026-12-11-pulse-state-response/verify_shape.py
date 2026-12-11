"""Verify rank-one ERK response diagnostics from the measured branch arms, without fitting."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


def near(x,y):
    np.testing.assert_allclose(x,y,rtol=2e-8,atol=2e-10)


def main(a):
    transfer=json.loads((a.transfers/"summary.json").read_text())
    shape=json.loads((a.shape/"summary.json").read_text())
    assert digest(a.weights)==transfer["weights_sha"]
    with np.load(a.weights,allow_pickle=False) as w:ky,ka=w["rates"]
    # The off-diagonal element of exp(generator*t) is y(t) after a unit drive jump.
    vals,vecs=np.linalg.eig(np.array([[-ky,1.],[0.,-ka]]))
    minute=(vecs*np.exp(vals))@np.linalg.inv(vecs)
    k=np.array([np.linalg.matrix_power(minute,j)[0,1] for j in range(1,10)])
    k/=np.linalg.norm(k);near(k,shape["source_kernel"])
    proj=np.outer(k,k);resid=np.eye(9)-proj
    cases={};small={};all_fields=transfer["fields"]
    assert {p.name for p in a.transfers.glob("*_branches.npz")}=={f+"_branches.npz" for f in all_fields}
    for field,meta in all_fields.items():
        rows=[];small[field]=0
        with np.load(a.transfers/(field+"_branches.npz"),allow_pickle=False) as z:
            keys=sorted({m.group(1) for key in z.files if (m:=re.fullmatch(r"(fixed_[0-9]+)_track",key))})
            assert len(keys)==meta["branch"]["evaluated"].get("fixed",{}).get("pairs",0)
            for key in keys:
                t,s,gap=z[key+"_event"];j=int(key.split("_")[1])
                record=meta["branch"]["proposed_pairs"][j]
                np.testing.assert_array_equal([t,s,gap],[record[name] for name in ("t","sham","gap")])
                for v,other in ((t,s),(s,t)):
                    assert set(range(int(v)-11,int(v))).isdisjoint(range(int(other),int(other)+10))
                ids=z[key+"_track"];assert len(np.unique(ids))==len(ids)
                if len(ids)<4:small[field]+=1;continue
                on=z[key+"_event_truth"]-z[key+"_event_hist"][:,0,None]
                off=z[key+"_sham_truth"]-z[key+"_sham_hist"][:,0,None]
                change=(on-off)[:,1:10].astype(float);near(change,z[key+"_truth"][:,1:10])
                order=np.argsort(ids)
                halves=np.vstack([np.average(change[order[j::2]],axis=0) for j in (0,1)])
                frozen=z[key+"_state_jump"][:,1:10].astype(float).mean(0)
                assert np.max(np.abs(frozen@resid))<=1e-7
                rows.append((key,halves,frozen))
        if rows:cases[field]=rows
    assert set(cases)==set(shape["fields"])
    means={name:np.mean([half.mean(0) for _,half,_ in rows],axis=0) for name,rows in cases.items()}
    checks={};expected={"source_kernel"}
    with np.load(a.shape/"shape_vectors.npz",allow_pickle=False) as archive:
        near(archive["source_kernel"],k)
        for field,rows in cases.items():
            old=shape["fields"][field];assert len(rows)==old["pairs"] and small[field]==old["missing_or_small"]
            others=sorted(set(cases)-{field});assert old["template_training_fields"]==others
            other_mean=np.mean([means[n] for n in others],axis=0) if others else np.zeros(9)
            extra=np.outer(other_mean,other_mean)/(other_mean@other_mean) if np.linalg.norm(other_mean)>1e-8 else None
            error={};cross=[]
            for key,halves,frozen in rows:
                left,right=halves
                cross.append([np.mean(left*right),np.mean((left@proj)*(right@proj)),np.mean((left@resid)*(right@resid))])
                for i,direction in enumerate(("A","B")):
                    cal,target=halves[i],halves[1-i]
                    vec=dict(calibration=cal,target=target,zero=0*target,source_shape=cal@proj,
                             empirical_half=cal,source_oracle=target@proj,frozen=frozen)
                    if extra is not None:vec["other_field_shape"]=cal@extra
                    near((target-vec["source_oracle"])@k,0.)
                    for method,val in vec.items():
                        name="_".join((field,key,direction,method));expected.add(name);near(val,archive[name])
                        if method not in ("calibration","target"):
                            error.setdefault(method,[]).append(float(np.mean((val-target)**2)))
            rmse={m:float(np.sqrt(np.mean(values))) for m,values in error.items()}
            assert set(rmse)==set(old["rmse"])
            for m,num in rmse.items():near(num,old["rmse"][m])
            pooled=np.mean(cross,axis=0);near(pooled[0],pooled[1]+pooled[2])
            near(pooled,[old[k] for k in ("cross_half_inner_product","cross_half_in_source_shape","cross_half_outside_source_shape")])
            near(means[field],old["mean_measured_curve_1_to_9"])
            near(np.sqrt(np.mean((means[field]@resid)**2)),old["single_field_mean_shape_residual_rmse"])
            checks[field]=dict(pairs=len(rows),cross_half_outside_source_shape=float(pooled[2]),rmse=rmse)
        assert set(archive.files)==expected
    receipt=dict(verified=True,weights_sha=digest(a.weights),transfer_summary_sha=digest(a.transfers/"summary.json"),
                 shape_summary_sha=digest(a.shape/"summary.json"),vectors_sha=digest(a.shape/"shape_vectors.npz"),
                 verifier_sha=digest(Path(__file__)),fields=checks,zero_splittable_fields=sorted(set(all_fields)-set(cases)),
                 scope="Both halves share illumination, imaging and schedule. Other-field shapes are outcome-informed diagnostics.")
    (a.shape/"verification.json").write_text(json.dumps(receipt,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("weights","transfers","shape"):p.add_argument("--"+key,type=Path,required=True)
    main(p.parse_args())
