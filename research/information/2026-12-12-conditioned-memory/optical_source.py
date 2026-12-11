"""Fetch a disjoint set of public optical recordings without storing the parent ZIP."""

import argparse
import io
import json
from pathlib import Path
import zipfile
import hashlib
import zlib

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
    p.add_argument("--staged",type=Path)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    if a.staged:
        staged=json.loads((a.staged/"members.json").read_text(encoding="utf-8"))
    else:
        tail=SIZE-65536
        book=zipfile.ZipFile(io.BytesIO(get_bytes(tail,SIZE-1)))
    summary={}
    for c in (20,25,30,35,40,50):
        name=f"min3_mean{c}"
        if a.staged:
            record=staged[name]
            data=zlib.decompress((a.staged/(name+".deflate")).read_bytes(),-15)
            assert len(data)==record["bytes"] and f"{zlib.crc32(data):08x}"==record["crc32"]
            path=a.out/(name+".csv")
            path.write_bytes(data)
            digest=hashlib.sha256(data).hexdigest()
        else:
            info,=[i for i in book.infolist() if i.filename.endswith("/interval_encoding/"+name+".csv")]
            path,digest=extract(info,tail,a.out)
            record=dict(member=info.filename,crc32=f"{info.CRC:08x}",zip_datetime=list(info.date_time))
        seq=field(path)
        np.savez_compressed(a.out/(name+".npz"),**seq)
        summary[name]=dict(member=record["member"],sha256=digest,crc32=record["crc32"],
                           cells=seq["y"].shape[0],minutes=seq["y"].shape[1],
                           pulses=int(seq["light"].sum()),zip_datetime=record["zip_datetime"])
        print(name,summary[name],flush=True)
    (a.out/"source.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
