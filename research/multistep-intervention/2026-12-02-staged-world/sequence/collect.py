"""Extract compact tracked reporter panels at additional measured slot durations."""
import hashlib
import io
import json
import struct
import sys
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"midpoint-prediction-diagnostics/2026-12-02-state-reuse"/"pulses"))
from prepare import SIZE, URL, panel


def download(pos, end):
    for attempt in range(6):
        url=URL if attempt%2==0 else URL.replace("/records/","/api/records/")+"/content"
        try:
            with requests.get(url,params={"part":f"{pos}-{end}","v":attempt},
                              headers={"Range":f"bytes={pos}-{end}"},stream=True,timeout=(15,60)) as r:
                if r.status_code==429:
                    time.sleep(int(r.headers.get("Retry-After","20")))
                r.raise_for_status()
                if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {pos}-{end}/{SIZE}":
                    raise ValueError("Incomplete range response")
                b=r.content
            assert len(b)==end-pos+1
            return b
        except (requests.RequestException, ValueError) as exc:
            if attempt==5:raise
            print(pos,end,type(exc).__name__,"retry",attempt+1,flush=True)
            time.sleep(2**attempt)


def read_member(info, start):
    pos=start+info.header_offset
    end=min(SIZE-1,pos+info.compress_size+4095)
    b=download(pos,end)
    offset=30+sum(struct.unpack_from("<HH",b,26))
    assert b[:4]==b"PK\x03\x04" and offset<=4096
    data=zlib.decompress(b[offset:offset+info.compress_size],-15)
    assert len(data)==info.file_size and zlib.crc32(data)==info.CRC
    return data


def main():
    start = SIZE-65536
    cache=HERE/"cache"
    cache.mkdir(exist_ok=True)
    central=cache/"directory.bin"
    if not central.exists():
        central.write_bytes(download(start,SIZE-1))
    with zipfile.ZipFile(io.BytesIO(central.read_bytes())) as archive:
        members = {i.filename.split("/")[-1]:i for i in archive.infolist()}
    jobs = [(p,r,v) for p in (3,5,7,15) for r in range(1,6) for v in (1,2)
            if f"binary_rep{r}_pos{v:02d}_period{p}.csv" in members
            and ((v==1 and (p in (5,15) or r>=4)) or (v==2 and r>=4))]
    def read(job):
        p,r,v = job
        key = f"binary_rep{r}_pos{v:02d}_period{p}.csv"
        info = members[key]
        cache=HERE/"cache"
        cache.mkdir(exist_ok=True)
        path=cache/(key+".npz")
        if path.is_file():
            with np.load(path,allow_pickle=False) as old:
                recovered=dict(old)
            receipt=json.loads(str(recovered.pop("receipt")))
            assert receipt["crc32"]==format(info.CRC,"08x")
            return f"p{p}_r{r}_v{v}",recovered,receipt
        data = read_member(info,start)
        extracted = panel(data)
        receipt={"member":info.filename,"size":len(data),"sha256":hashlib.sha256(data).hexdigest(),
                 "crc32":format(info.CRC,"08x"),"shape":list(extracted["y"].shape)}
        np.savez_compressed(path,receipt=json.dumps(receipt),**extracted)
        return (f"p{p}_r{r}_v{v}",extracted,
                receipt)
    arrays,info = {},{}
    with ThreadPoolExecutor(max_workers=3) as ex:
        for key,panel_data,receipt in ex.map(read,jobs):
            arrays.update({key+"_"+k:v for k,v in panel_data.items()})
            info[key] = receipt
            print(key,receipt["shape"],flush=True)
    np.savez_compressed(HERE/"durations.npz",**arrays)
    (HERE/"sources.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")

if __name__=="__main__":
    main()
