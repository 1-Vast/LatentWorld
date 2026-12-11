"""Post-hoc, within-cell temporal weighting test on strictly matched single-pulse branches."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


METHODS=("blind","original","uniform","reversed")


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):h.update(block)
    return h.hexdigest()


def near(x,y):
    np.testing.assert_allclose(x,y,rtol=3e-7,atol=2e-9)


def arm(z,key,name,tracks,eligible_events,residual,kernel):
    prefix=key+"_"+name+"_"
    cut=int(z[prefix+"cut"])
    target=int(z[key+("_target_index" if name=="event" else "_sham_index")])
    past=z[prefix+"past_index"].astype(int)
    np.testing.assert_array_equal(np.unique(past),past)
    assert len(past) and np.all(past+8<cut) and past[-1]+9==cut and cut-1-(past[0]+8)<=48 and target>=cut
    indices=np.searchsorted(eligible_events,past)
    np.testing.assert_array_equal(eligible_events[indices],past)
    values=residual[np.ix_(indices,tracks)].T
    read=np.isfinite(values)
    counts=read.sum(axis=1)
    np.testing.assert_array_equal(counts,z[prefix+"past_count"])
    assert np.all(counts>=1)
    # No normalisation to one: keeping the original total preserves observation-count shrinkage.
    successors=np.cumsum(read[:,::-1],axis=1)[:,::-1]
    age=(cut-1)-(past+8)
    weights=read*np.exp2(-age/48.)*np.exp2(-successors.astype(float))
    total=weights.sum(axis=1)
    flat=read*(total/counts)[:,None]
    reverse=np.zeros_like(weights)
    for row,valid in enumerate(read):
        reverse[row,valid]=weights[row,valid][::-1]
    near(flat.sum(1),total);near(reverse.sum(1),total)
    val=np.where(read,values,0.)
    memory={m:(w*val).sum(axis=1) for m,w in (("original",weights),("uniform",flat),("reversed",reverse))}
    near(memory["original"],z[prefix+"memory"])
    response=np.exp2(-(target-cut+1)/48.)*kernel
    near(memory["original"][:,None]*response,z[prefix+"if_pulse_unit_own"])
    near(z[prefix+"if_sham_unit_own"],0.)
    extra=dict(cut=np.array(cut),target=np.array(target),past_index=past,valid=read,residual=values,
               original_weights=weights,uniform_weights=flat,reversed_weights=reverse)
    return counts,{k:v[:,None]*response for k,v in memory.items()},extra


def field(data,ref,eta,kernel,path):
    bank={};stats={m:[] for m in METHODS};ncell=0;pair_counts=[]
    with np.load(data,allow_pickle=False) as z:
        events=z["history_pulse_index"].astype(int);residual=z["history_pulse_error"];track=z["track"]
        lookup={v:i for i,v in enumerate(track)};assert len(lookup)==len(track)
        bank.update(time=z["time"],light=z["light"],archive_tracks=track)
        keys=sorted((int(m[1]) for k in z.files if (m:=re.fullmatch(r"pair(\d+)_tracks",k))))
        np.testing.assert_array_equal(keys,np.arange(ref["coverage"]["scored_pairs"]))
        for i in keys:
            key="pair"+str(i);ids=z[key+"_tracks"];positions=np.array([lookup[v] for v in ids])
            assert len(np.unique(ids))==len(ids)
            c1,a,one=arm(z,key,"event",positions,events,residual,kernel)
            c2,b,two=arm(z,key,"sham",positions,events,residual,kernel)
            for meta in (one,two):
                for q in (int(one["target"]),int(two["target"])):
                    assert np.all((meta["past_index"]+8<q)|(meta["past_index"]-11>q+9))
            keep=(c1>=2)&(c2>=2)
            pred={"blind":z[key+"_blind"]}
            for m in ("original","uniform","reversed"):
                pred[m]=pred["blind"]+eta*(a[m]+b[m])/2
            near(pred["original"],z[key+"_own"]);near(pred["original"],z[key+"_direct"])
            pair_counts.append(dict(pair=i,total=int(len(ids)),both_at_least_two=int(keep.sum())))
            if keep.sum()<2:continue
            y=z[key+"_truth"][keep]
            ncell+=len(y)
            bank[key+"_track"]=ids[keep];bank[key+"_truth"]=y
            for tag,meta in (("event",one),("sham",two)):
                for k,v in meta.items():
                    bank[f"{key}_{tag}_{k}"]=v[keep] if np.ndim(v)==2 else v
            for m,values in pred.items():
                p=values[keep];err=p-y;bank[key+"_"+m]=p
                stats[m].append([np.mean(err**2),np.mean(err.mean(0)**2),
                                np.mean((err-err.mean(0))**2),np.mean((y-y.mean(0))**2)])
    bank["coverage_pair_id_total_both_at_least_two"]=np.asarray(
        [(r["pair"],r["total"],r["both_at_least_two"]) for r in pair_counts],dtype=int).reshape(-1,3)
    np.savez_compressed(path,**bank)
    windows=len(stats["original"]);report=dict(source_archive_sha=digest(data),paired_windows=len(keys),
               paired_cell_windows=sum(r["total"] for r in pair_counts),eligible_windows=windows,
               eligible_cell_windows=ncell,windows_without_two_eligible_cells=len(keys)-windows,scores={})
    main=ref.get("paired/prior_at_least_two")
    assert (main is None)==(windows==0)
    if not windows:return report
    assert (windows,ncell)==(main["windows"],main["cell_windows"])
    for m,v in stats.items():
        e,mean,center,null=np.mean(v,axis=0)
        result=dict(rmse=float(np.sqrt(e)),mean_curve_rmse=float(np.sqrt(mean)),between_cell_rmse=float(np.sqrt(center)),
                    centered_mse=float(center),centered_null_mse=float(null),
                    centered_r2=float(1-center/null) if null>0 else None)
        if m in ("original","blind"):
            prior=main["scores"]["own" if m=="original" else "blind"]
            for k,val in result.items():
                if val is None:assert prior[k] is None
                else:near(val,prior[k])
        report["scores"][m]=result
    return report


def main(args):
    prior=args.root/("memory_"+args.group);weights=args.root/"binary"/"weights.npz"
    summary=json.loads((prior/"summary.json").read_text());assert digest(weights)==summary["weights_sha"]
    with np.load(weights,allow_pickle=False) as w:ky,ka=w["rates"]
    with np.load(prior/"gain.npz",allow_pickle=False) as g:
        eta=float(g["gain"]);assert g["half_life"].item()==48
        np.testing.assert_array_equal(g["observation_offsets"],[5,6,7,8])
    near(eta,summary["training"]["gain"])
    minutes=np.arange(10);kernel=(np.exp(-ky*minutes)-np.exp(-ka*minutes))/(ka-ky)
    args.out.mkdir(parents=True,exist_ok=True)
    report=dict(group=args.group,gain=eta,source_weights_sha=summary["weights_sha"],gain_sha=digest(prior/"gain.npz"),
                memory_summary_sha=digest(prior/"summary.json"),group_fields=sorted(summary["external_sha"]),
                binary_controls_repeat_across_groups=True,fields={})
    for name,info in summary["test"].items():
        report["fields"][name]=field(prior/(name+".npz"),info,eta,kernel,args.out/(name+".npz"))
    (args.out/"summary.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("root","out"):parser.add_argument("--"+k,required=True,type=Path)
    parser.add_argument("--group",required=True,choices=("irregular","beas1","beas2"))
    main(parser.parse_args())
