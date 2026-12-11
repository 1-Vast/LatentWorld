"""Transport the frozen shallow fit to continuous exposure and score a fixed allocation budget."""
import argparse
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from openpyxl import load_workbook
from scipy.optimize import linear_sum_assignment

from memory import features, integrated, read_json, regret
from serial_flow import Culture
from shape import H

RAW = Path("/root/autodl-tmp/lcw_culture30_20261203.n3DUWt/howard/Raw Data/BT474_Serial_Treatment.xlsx")
RAW_HASH = "89eb72a7c8af4f10ea0e0fc218a38e3675daed915dc76beb440a96a5d58ea771"

def extra_panel(folder):
    manifest = read_json(folder/"sources.json")
    for f in manifest["files"]:
        raw = (folder/Path(f["path"]).name).read_bytes()
        assert len(raw) == f["bytes"] and sha256(raw).hexdigest() == f["sha256"]
    assert sha256(RAW.read_bytes()).hexdigest() == RAW_HASH
    wb = load_workbook(RAW, read_only=True, data_only=True)
    content = list(wb.active.values)
    wb.close()
    assert "GH1950" in content[0][0]
    header = next(r for r in content if str(r[1]).lower() == "elapsed")
    observed = [r for r in content if isinstance(r[0], datetime)]
    samples, authors, matched = {}, {}, {}
    for n in (3,4,5):
        def sheet(pattern):
            return load_workbook(next(folder.glob(pattern)),read_only=True,data_only=True)

        with_sheet = sheet(f"*_{n}treat_conditions.xlsx")
        ws = with_sheet.active
        values = [ws[k].value for k in ("B3","B6","B9","B12")]
        with_sheet.close()
        n_well, last_on, first_frame, hours = values
        assert n_well == 12 and isinstance(last_on,datetime) and isinstance(first_frame,datetime)
        assert abs((last_on-first_frame).total_seconds()/3600-hours) < 1e-8
        origin = hours - 24*(n-1)
        assert abs(origin-41.0333333333)<1e-8
        panel = sheet(f"*_{n}treat_working*.xlsx")
        data = np.asarray(list(panel.active.values),float)
        panel.close()
        data = data[np.isfinite(data[:,0])]
        time = np.array([(r[0]-first_frame).total_seconds()/3600-origin for r in observed])
        cols = [(i,re.fullmatch(fr"{n} Treat\s*\(([A-H]\d+)\)",str(x))) for i,x in enumerate(header)]
        selected = [(i,m.group(1)) for i,m in cols if m]
        assert len(selected)==12
        raw_count=np.array([[r[i] for i,_ in selected] for r in observed],float)
        keep = (time>=-42)&(time<=221)
        time,raw_count = time[keep],raw_count[keep]
        assert np.all(np.diff(time)>0) and np.isfinite(raw_count).all() and (raw_count>=0).all()
        pos = np.abs((time[:,None]+origin)-data[None,:,0]).argmin(1)
        assert np.max(abs(time+origin-data[pos,0]))<.03
        author_count = data[pos,1:]
        assert np.isfinite(author_count).all() and (author_count>=0).all()
        predose = time<0
        a,b=(np.diff(np.log1p(v[predose]),axis=0) for v in (raw_count,author_count))
        distance=np.abs(a[:,:,None]-b[:,None,:]).mean(0)
        ii,jj=linear_sum_assignment(distance)
        assert np.array_equal(ii,np.arange(12)) and distance[ii,jj].max()<.03
        matched[n] = {"max_predose_match_error":float(distance[ii,jj].max()),"early_frames":int(predose.sum())}
        authors[n]=np.log1p(author_count[:,jj])
        before = np.flatnonzero((time<0)&(time>=-30))
        assert len(before)>=2
        origin_idx = int(before[-1])
        log = np.log1p(raw_count)
        begin = tuple((24.*j,24.*(j+1)) for j in range(n))
        samples[n] = [Culture("GH1950","BT474",well,"held",begin,.35,time,y,origin_idx,
                              np.polyfit(time[before]/24,y[before],1)[0]) for (_,well),y in zip(selected,log.T)]
    return samples, authors, matched


def compute_new(samples, authors, fits, models, lines):
    records = []
    for depth in (3,4):
        prefix = samples[depth][0].pulse
        extra = samples[depth+1][0].pulse[-1]
        start = extra[0]
        true, author, rows = [], [], []
        clock = samples[depth][0].time
        idx = clock.searchsorted(start)-1
        end = (np.abs(clock[:,None]-(start+H))).argmin(0)
        assert np.max(abs(clock[end]-start-H)) < 4
        ftime = clock[end]
        cut = clock[idx]
        for count in (depth,depth+1):
            block = []
            for c in samples[count]:
                np.testing.assert_allclose(c.time,clock,atol=1e-8,rtol=0)
                block.append(c.count[end]-c.count[idx])
                f = features(c,prefix,extra,cut,ftime,models,lines)
                rows.append({name:v@fits[name if name in fits else name.rsplit("_",1)[0]+"_full"]["coefficients"]
                             for name,v in f.items() if name!="linear_zero"})
            true.append(np.mean(block,axis=0))
            author.append((authors[count][end]-authors[count][idx]).mean(axis=1))
        forecast = {k:np.stack([d[k] for d in rows]).mean(0) for k in rows[0]}
        np.testing.assert_allclose(forecast["linear_full"],forecast["linear_last"],atol=1e-12,rtol=0)
        records.append(dict(plate="GH1950",depth=depth,elapsed=ftime-start,
                            actual={"raw":true[1]-true[0],"working_log1p":author[1]-author[0]},
                            forecasts=forecast,well_arms=[12,12],forecast_by_well=rows,cut_h=cut))
    return records


def allocation(group, target, at=48.):
    group = sorted(group,key=lambda m:m["depth"])
    for x in group:
        if not x["elapsed"][0] <= at <= x["elapsed"][-1]:
            raise ValueError("Allocation target is outside observed support")
    benefit = -np.array([np.interp(at,m["elapsed"],m["actual"][target]) for m in group])
    true_difference = float(benefit[1]-benefit[0])
    result = {"actual_deep_minus_early":true_difference,"models":{}}
    for key in group[0]["forecasts"]:
        forecast = -np.array([np.interp(at,m["elapsed"],m["forecasts"][key]) for m in group])
        delta = float(forecast[1]-forecast[0])
        chosen = (1 if delta > 1e-12 else 0) if abs(delta)>1e-12 else None
        loss = float((benefit.max() - (benefit[chosen] if chosen is not None else benefit.mean()))/2)
        result["models"][key] = dict(predicted_deep_minus_early=delta,action=chosen,regret_per_cohort=loss)
    result["constant"] = {"earlier":max(true_difference,0.)/2,"later":max(-true_difference,0.)/2}
    return result


def run(source, shape_dir, inputs, primary, output):
    metadata = read_json(primary/"scores.json")
    base = read_json(source/"runs/frozen/summary.json")
    tests = read_json(primary/"predictions.json")
    m = read_json(shape_dir/"results/primary/scores.json")["menus"]
    for t in tests:
        facts, = [u for u in m if u["plate"]==t["plate"] and u["history_pulses"]==t["depth"]]
        t["elapsed"] = facts["elapsed_h"]
    samples, authors, matched = extra_panel(inputs)
    novel = compute_new(samples,authors,metadata["fits"],base["models"],base["lines"])
    C = metadata["threshold_ceiling"]
    extra_scores = {}
    for target in novel[0]["actual"]:
        extra_scores[target]={}
        for method in novel[0]["forecasts"]:
            forecast = np.stack([r["forecasts"][method] for r in novel])
            actual = np.stack([r["actual"][target] for r in novel])
            extra_scores[target][method]=dict(branch_mae=float(np.abs(forecast-actual).mean()),
                                          regret_fixed=float(regret(-actual,-forecast,C/2).mean()),
                                          regret_integrated=float(integrated(-actual,-forecast,C).mean()))
    allocated = {"GH1950":{target:allocation(novel,target) for target in novel[0]["actual"]}}
    correction = read_json(shape_dir/"results/correction/corrected.json")["common_clock"]
    for plate,data in correction.items():
        group = [r for r in tests if r["plate"]==plate]
        allocated[plate] = {k:allocation(group,k) for k in ("raw","raw_matched","author")}
        index=data["horizon_h"].index(48.)
        for name,ref in (("raw_matched","raw_log_double_difference"),("author","corrected_log_double_difference")):
            np.testing.assert_allclose(allocated[plate][name]["actual_deep_minus_early"],
                                       -data[ref][index],atol=1e-12,rtol=0)
    def convert(value):
        if isinstance(value,np.ndarray):
            return value.tolist()
        raise TypeError(type(value))
    output.mkdir(exist_ok=True,parents=True)
    (output/"transport_scores.json").write_text(json.dumps(dict(transport=extra_scores,allocation=allocated,match=matched),
                                   default=convert,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    (output/"transport_predictions.json").write_text(json.dumps(novel,default=convert,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("source","shape_dir","inputs","primary","out"):
        p.add_argument(k,type=Path)
    a=p.parse_args()
    run(a.source,a.shape_dir,a.inputs,a.primary,a.out)
