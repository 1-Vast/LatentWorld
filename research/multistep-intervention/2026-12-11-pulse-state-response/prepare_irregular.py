"""Read the four preregistered irregular ERK stimulation files from the author ZIP."""
import argparse
import hashlib
import io
import json
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests


URL = "https://zenodo.org/records/7808385/files/Nalecz-Jawecki_et_al--Source_Data.zip"
SIZE = 723609060
CONDITIONS = [f"min{gap}_optmean_rep{rep}" for gap in (10,20) for rep in (1,2)]


def get_bytes(first, last):
    for attempt in range(4):
        try:
            with requests.get(URL, params={"download":1,"slice":f"{first}-{last}"},
                              headers={"Range":f"bytes={first}-{last}"}, timeout=(15,95),
                              stream=True) as response:
                response.raise_for_status()
                expected = f"bytes {first}-{last}/{SIZE}"
                if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                    raise ValueError(f"Unexpected HTTP range for {first}-{last}")
                data = response.content
            if len(data) != last-first+1:
                raise ValueError("Incomplete ZIP range")
            return data
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            time.sleep(3*(attempt+1))


def extract(info, tail, output):
    raw = output / Path(info.filename).name
    if raw.is_file():
        data = raw.read_bytes()
    else:
        first = tail+info.header_offset
        header = get_bytes(first, first+29)
        assert header[:4] == b"PK\x03\x04" and info.compress_type == zipfile.ZIP_DEFLATED
        name_len, extra = struct.unpack_from("<HH", header, 26)
        first += 30+name_len+extra
        end = first+info.compress_size
        stride = 2*1024*1024
        chunks = [(a,min(a+stride,end)-1) for a in range(first,end,stride)]
        with ThreadPoolExecutor(max_workers=4) as executor:
            packed = b"".join(executor.map(lambda ab:get_bytes(*ab),chunks))
        data = zlib.decompress(packed,-15)
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"ZIP member check failed: {info.filename}")
    if not raw.is_file():
        tmp = raw.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(raw)
    return raw, hashlib.sha256(data).hexdigest()


def read_field(path):
    nuc, img = "nuc_ERKKTR_intensity_mean","img_ERKKTR_intensity_mean"
    df = pd.read_csv(path, usecols=["track_id","time_in_minutes","is_light_pulse",nuc,img])
    if df.duplicated(["track_id","time_in_minutes"]).any():
        raise ValueError(f"Duplicate cell-minute in {path}")
    pulse = df["is_light_pulse"].astype(str).str.lower().map({"0":0,"1":1,"false":0,"true":1})
    if pulse.isna().any():
        raise ValueError("Unrecognized stimulus value")
    grouped = pulse.groupby(df["time_in_minutes"])
    assert grouped.nunique().max()==1
    grouped = grouped.first().sort_index()
    minutes = grouped.index.to_numpy(dtype=int)
    assert np.all(np.diff(minutes)==1)
    ids = np.sort(df.track_id.unique())[:96]
    selected = df[df.track_id.isin(ids)].copy()
    valid = (selected[nuc]>0) & (selected[img]>0)
    selected["y"] = np.nan
    selected.loc[valid,"y"] = np.log(selected.loc[valid,nuc]/selected.loc[valid,img])
    signal = selected.pivot(index="track_id",columns="time_in_minutes",values="y")
    signal = signal.reindex(index=ids,columns=minutes).to_numpy(dtype=np.float32)
    return dict(time=minutes,track=ids,y=signal,light=grouped.to_numpy(dtype=np.int8))


def main(folder):
    folder.mkdir(parents=True,exist_ok=True)
    tail = SIZE-65536
    files = zipfile.ZipFile(io.BytesIO(get_bytes(tail,SIZE-1)))
    summary = {}
    for condition in CONDITIONS:
        end = "/interval_encoding_with_minimal_gap/"+condition+".csv"
        info, = [i for i in files.infolist() if i.filename.endswith(end)]
        path, digest = extract(info,tail,folder)
        field = read_field(path)
        times = field["time"][field["light"].astype(bool)]
        np.savez_compressed(folder/(condition+".npz"),**field)
        summary[condition] = dict(member=info.filename,sha256=digest,crc32=f"{info.CRC:08x}",
            tracks=len(field["track"]),time_range=field["time"][[0,-1]].tolist(),
            pulses=len(times),first_pulse=int(times[0]),last_pulse=int(times[-1]),
            gap_range=np.asarray([np.diff(times).min(),np.diff(times).max()]).tolist())
        print(condition,summary[condition],flush=True)
    (folder/"source.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    main(parser.parse_args().out)
