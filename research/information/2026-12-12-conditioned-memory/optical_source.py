"""Fetch a disjoint set of public optical recordings without storing the parent ZIP."""

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from prepare_irregular import SIZE, extract, get_bytes


def field(csv):
    nuc="nuc_ERKKTR_intensity_mean"
    image="img_ERKKTR_intensity_mean"
    source=pd.read_csv(csv,usecols=["track_id","time_in_minutes","is_light_pulse",nuc,image])
    assert not source.duplicated(["track_id","time_in_minutes"]).any()
    pulses=source.groupby("time_in_minutes").is_light_pulse
    assert pulses.nunique().max()==1
    pulse=pulses.first().astype(str).str.lower().map({"0":0,"1":1,"false":0,"true":1})
    assert not pulse.isna().any()
    time=pulse.index.to_numpy(dtype=int)
    assert np.all(np.diff(time)==1)
    mask=(source[nuc]>0)&(source[image]>0)
    source["y"]=np.nan
    source.loc[mask,"y"]=-np.log(source.loc[mask,nuc]/source.loc[mask,image])
    signal=source.pivot(index="track_id",columns="time_in_minutes",values="y")
    return dict(time=time,track=signal.index.to_numpy(),light=pulse.to_numpy(dtype=np.int8),
                y=signal.reindex(columns=time).to_numpy(dtype=np.float32))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    tail=SIZE-65536
    book=zipfile.ZipFile(io.BytesIO(get_bytes(tail,SIZE-1)))
    summary={}
    for c in (20,25,30,35,40,50):
        name=f"min3_mean{c}"
        info,=[i for i in book.infolist() if i.filename.endswith("/interval_encoding/"+name+".csv")]
        path,digest=extract(info,tail,a.out)
        seq=field(path)
        np.savez_compressed(a.out/(name+".npz"),**seq)
        summary[name]=dict(member=info.filename,sha256=digest,crc32=f"{info.CRC:08x}",
                           cells=seq["y"].shape[0],minutes=seq["y"].shape[1],
                           pulses=int(seq["light"].sum()),zip_datetime=list(info.date_time))
        print(name,summary[name],flush=True)
    (a.out/"source.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
