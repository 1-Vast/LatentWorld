"""Acquire the defined cross-day MCF10A panel from official ZIP members."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import argparse
from pathlib import Path
import zipfile

import numpy as np

from source_archive import SIZE, URL, member, panel, read_slice


PERIODS = (3, 10, 15)
DAYS = ("2021-04-27", "2021-04-28", "2021-04-29", "2021-05-01", "2021-05-02")


def get(info, offset, folder, rep, view, period, cached, legacy):
    name = Path(info.filename).stem
    data, manifest = (folder/f"{name}{suffix}" for suffix in (".npz", ".json"))
    if data.is_file() and manifest.is_file():
        result=json.loads(manifest.read_text())
        assert result["member"]==info.filename and result["crc32"]==f"{info.CRC:08x}"
        assert hashlib.sha256(data.read_bytes()).hexdigest()==result["sha256_panel"]
        return result
    candidate=cached/f"{name}.csv.npz"
    if candidate.is_file():
        with np.load(candidate,allow_pickle=False) as src:
            receipt=json.loads(src["receipt"].item())
            assert receipt["member"]==info.filename and receipt["crc32"]==f"{info.CRC:08x}"
            assert receipt["size"]==info.file_size
            checksum=receipt["sha256"]
            packed={k:src[k] for k in ("time","track","y","light")}
        origin="project_cache"
    elif period==10 and (view==1 or rep in (4,5)):
        prefix="" if view==1 else "complement-"
        receipt=next(x for x in json.loads((legacy/f"{prefix}source.json").read_text())["sources"]
                     if x["member"]==info.filename)
        assert receipt["archive_crc32"]==f"{info.CRC:08x}"
        checksum=receipt["csv_sha256"]
        with np.load(legacy/f"{prefix}panel.npz",allow_pickle=False) as src:
            packed={k:src[f"r{rep}_{k}"] for k in ("time","track","y","light")}
        origin="verified_legacy_pack"
    else:
        raw=member(info,offset)
        packed=panel(raw)
        checksum=hashlib.sha256(raw).hexdigest()
        origin="author_zip_member"
    with (folder/f"{name}.npz.part").open("wb") as fh:
        np.savez_compressed(fh,**packed)
    (folder/f"{name}.npz.part").replace(data)
    detail=dict(member=info.filename, file=data.name, rep=rep, view=view, period=period, day=DAYS[rep-1],
                crc32=f"{info.CRC:08x}", uncompressed=info.file_size,
                sha256_csv=checksum, origin=origin,
                sha256_panel=hashlib.sha256(data.read_bytes()).hexdigest(),
                n_track=len(packed["track"]), n_time=len(packed["time"]),
                pulse_times=packed["time"][packed["light"]==1].tolist())
    manifest.write_text(json.dumps(detail,indent=2)+"\n")
    print(name,detail["n_track"],detail["n_time"],flush=True)
    return detail


def main(folder,cached,legacy):
    folder.mkdir(parents=True,exist_ok=True)
    tail=folder/"directory.bin"
    start=SIZE-65536
    if not tail.exists():
        tail.write_bytes(read_slice(start,SIZE-1))
    with zipfile.ZipFile(io.BytesIO(tail.read_bytes())) as archive:
        jobs=[]
        for period in PERIODS:
            for rep in range(1,6):
                for view in (1,2):
                    name=f"binary_rep{rep}_pos{view:02d}_period{period}.csv"
                    match,=(x for x in archive.infolist() if x.filename.endswith("/"+name))
                    jobs.append((match,start,folder,rep,view,period,cached,legacy))
    ok,failed=[],[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures=[pool.submit(get,*job) for job in jobs]
        for job,future in zip(jobs,futures):
            try:
                ok.append(future.result())
            except Exception as exc:
                failed.append(dict(member=job[0].filename,error=str(exc)))
    data=dict(source=URL,doi="10.5281/zenodo.7808385",archive_length=SIZE,license="CC BY 4.0",
              panels=ok,failed=failed)
    (folder/"source.json").write_text(json.dumps(data,indent=2)+"\n")
    if failed:
        raise RuntimeError(f"Acquired {len(ok)} panels and {len(failed)} failed.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--cached",type=Path,required=True)
    p.add_argument("--legacy",type=Path,required=True)
    a=p.parse_args()
    main(a.folder,a.cached,a.legacy)
