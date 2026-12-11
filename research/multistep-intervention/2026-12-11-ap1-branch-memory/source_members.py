"""Retrieve the publisher's main figure workbook by an exact ZIP member range."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
from urllib.request import Request, urlopen
from zipfile import ZipFile
import zlib


ZIP_SIZE = 15061232
ZIP = ("https://static-content.springer.com/esm/art%3A10.1038%2Fs41467-026-70862-w/"
       "MediaObjects/41467_2026_70862_MOESM4_ESM.zip")
MEMBER = "sourcedata/mainfigures_sourcedata(AutoRecovered).xlsx"
COMMIT = "ed565d810bd1aa0b067c761c13bfb98989240417"
DESIGN = ("https://raw.githubusercontent.com/arjunrajlaboratory/cellularmemory/"
          +COMMIT+"/extractedData/burninrnaseq/202208/studydesign.tsv")


def fetch_range(region):
    start, stop = region
    header = f"bytes={start}-{stop-1}"
    request = Request(ZIP, headers={"Range":header,"Accept-Encoding":"identity"})
    with urlopen(request,timeout=60) as f:
        assert f.status == 206
        assert f.headers["Content-Range"] == f"{header.replace('=', ' ')}/{ZIP_SIZE}"
        data = f.read(stop-start+1)
    assert len(data) == stop-start
    return data


def directory(member):
    tail_start = ZIP_SIZE - 65536
    data = fetch_range((tail_start, ZIP_SIZE))
    end = data.rfind(b"PK\x05\x06")
    footer = struct.unpack_from("<4s4H2LH", data, end)
    seen, i = [], footer[6] - tail_start
    for _ in range(footer[4]):
        f = struct.unpack_from("<4s6H3L5H2L", data, i)
        assert f[0] == b"PK\x01\x02"
        name = data[i+46:i+46+f[10]].decode("utf-8")
        if name == member:
            seen.append(dict(size=f[9], packed=f[8], crc32=f[7], offset=f[-1], method=f[4], name=name))
        i += 46 + sum(f[10:13])
    assert len(seen) == 1
    return seen[0]


def get_workbook(out, member, filename):
    meta = directory(member)
    local = fetch_range((meta["offset"],meta["offset"]+30))
    h = struct.unpack("<4s5H3L2H", local)
    assert h[0] == b"PK\x03\x04" and h[3] == meta["method"] == 8
    start = meta["offset"] + 30 + h[-1] + h[-2]
    target = out / filename
    if target.is_file():
        x = target.read_bytes()
    else:
        end = start+meta["packed"]
        spans = [(i,min(end,i+2**19)) for i in range(start,end,2**19)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            x = zlib.decompress(b"".join(pool.map(fetch_range,spans)),-15)
        assert len(x) == meta["size"] and zlib.crc32(x) == meta["crc32"]
        target.write_bytes(x)
    assert len(x) == meta["size"] and zlib.crc32(x) == meta["crc32"]
    with ZipFile(target) as f:
        assert f.testzip() is None
    return dict(meta, url=ZIP, sha256=hashlib.sha256(x).hexdigest())


def get_design(out):
    dest = out/"studydesign.tsv"
    if not dest.is_file():
        with urlopen(DESIGN,timeout=30) as f:
            raw = f.read(2**20)
        assert len(raw.decode("utf-8").splitlines()) == 193
        dest.write_bytes(raw)
    return dict(url=DESIGN,sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--supplement",action="store_true")
    args = p.parse_args()
    dest = args.out
    dest.mkdir(exist_ok=True,parents=True)
    if args.supplement:
        info = get_workbook(dest,"sourcedata/supplementaryfigures_sourcedata.xlsx","supplement_source.xlsx")
        name = "supplement_manifest.json"
    else:
        info = dict(study_design=get_design(dest), main_workbook=get_workbook(dest,MEMBER,"main_source.xlsx"))
        name = "member_manifest.json"
    (dest/name).write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
