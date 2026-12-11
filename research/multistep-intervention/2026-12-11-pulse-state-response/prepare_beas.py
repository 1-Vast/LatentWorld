"""Read four dated control wells from the registered BEAS-2B Zenodo ZIP64 deposit."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import tempfile
import time
import zipfile
import zlib

import numpy as np
import pandas as pd
import requests
import yaml


URL = "https://zenodo.org/records/15282876/files/Nalecz-Jawecki_et_al--Source_Data.zip"
SIZE = 4531386188
ROOT = "Nalecz-Jawecki_et_al--Source_Data"
DATES = ("2024-10-22","2024-11-27","2024-12-23","2025-02-04")
CHUNK = 4*1024*1024


class ArchiveReader(io.RawIOBase):
    """ZIP64 uses absolute offsets. Keep the directory tail and read only opened members."""
    def __init__(self):
        self.session = requests.Session()
        self.pos = 0
        self.tail = self.fetch(SIZE-65536,SIZE)

    def fetch(self,a,b):
        for attempt in range(4):
            try:
                with self.session.get(URL,params={"download":1,"slice":f"{a}-{b-1}"},
                     headers={"Range":f"bytes={a}-{b-1}","Accept-Encoding":"identity"},
                     timeout=(15,90),stream=True) as r:
                    r.raise_for_status()
                    if r.status_code!=206 or r.headers.get("Content-Range")!=f"bytes {a}-{b-1}/{SIZE}":
                        raise ValueError("Exact byte range unavailable; abort full-object response")
                    buf=r.raw.read(b-a)
                    if len(buf)!=b-a:
                        raise OSError("Incomplete archive range")
                    return buf
            except (requests.RequestException,OSError,ValueError) as exc:
                if attempt==3:
                    raise RuntimeError(f"Could not read bytes {a}:{b}") from exc
                time.sleep(1+attempt)

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos=(0,self.pos,SIZE)[whence]+offset
        return self.pos

    def tell(self):
        return self.pos

    def read(self, size=-1):
        a=self.pos
        b=SIZE if size<0 else min(a+size,SIZE)
        if b<=a:
            return b""
        self.pos=b
        if a>=SIZE-len(self.tail):
            return self.tail[a-SIZE+len(self.tail):b-SIZE+len(self.tail)]
        return b"".join(self.fetch(i,min(i+CHUNK,b)) for i in range(a,b,CHUNK))

    def close(self):
        self.session.close()
        super().close()


def fingerprint(path):
    h=hashlib.sha256()
    crc=0
    with path.open("rb") as f:
        for block in iter(lambda:f.read(CHUNK),b""):
            h.update(block)
            crc=zlib.crc32(block,crc)
    return h.hexdigest(),crc


def materialize(z, name, dest):
    info=z.getinfo(str(name))
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.is_file() and dest.stat().st_size==info.file_size:
        sha,crc=fingerprint(dest)
        if crc==info.CRC:
            return dict(member=info.filename,size=info.file_size,crc32=f"{crc:08x}",sha256=sha)
    # zipfile checks the outer member CRC on reaching EOF; the CSV is also a gzip member.
    with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as tmp:
        stage=Path(tmp.name)
    try:
        with z.open(info) as src, stage.open("wb") as f:
            for block in iter(lambda:src.read(CHUNK),b""):
                f.write(block)
        sha,crc=fingerprint(stage)
        if stage.stat().st_size!=info.file_size or crc!=info.CRC:
            raise ValueError("Archive member length/CRC mismatch")
        os.replace(stage,dest)
    finally:
        stage.unlink(missing_ok=True)
    return dict(member=info.filename,size=info.file_size,crc32=f"{crc:08x}",sha256=sha)


def select(meta,date):
    if str(meta["date"])!=date or meta["cell_line"]!="BEAS2B" or meta["seconds_per_timepoint"]!=60:
        raise ValueError("Unexpected experiment identity or clock")
    controls=[w for w in meta["wells"] if not w.get("inhibitors") and float(w["exposition"])==.1]
    controls.sort(key=lambda x:(int(x["repetition"]),x["path_tracks"]))
    if [w["repetition"] for w in controls]!=[1,2]:
        raise ValueError("Expected two untreated, nominal 0.1-s wells")
    pulses=np.asarray(meta["pulses"])
    if pulses.ndim!=1 or pulses.dtype.kind not in "iu" or np.any(np.diff(pulses)<=0) or np.any(pulses%60):
        raise ValueError("Malformed recorded pulse clock")
    return controls,pulses


def panel(path,pulses,background):
    nuc,img="nuc_ERKKTR_intensity_mean","img_ERKKTR_intensity_mean"
    receptor="img_OptoFGFR_intensity_mean"
    cols=["track_id","time_in_seconds",nuc,img,receptor]
    header=pd.read_csv(path,nrows=0,compression="gzip").columns
    if any(k not in header for k in cols):
        raise ValueError("16-bit nuclear and whole-image ERK-KTR measurements both required")
    frame=pd.read_csv(path,usecols=cols,compression="gzip")
    for k in ("track_id","time_in_seconds"):
        x=frame[k].to_numpy()
        if not np.isfinite(x).all() or np.any(x!=np.floor(x)):
            raise ValueError("Expected numeric integral track identity and seconds")
        frame[k]=x.astype(np.int64)
    if (frame.time_in_seconds%60).any() or frame.duplicated(["track_id","time_in_seconds"]).any():
        raise ValueError("Unexpected clock grid or duplicate track/time")
    axis=np.arange(frame.time_in_seconds.min()//60,frame.time_in_seconds.max()//60+1,dtype=np.int64)
    ids=np.unique(frame.track_id)[:96]
    if not len(ids) or not np.all(np.isin(pulses//60,axis)):
        raise ValueError("Registered control track acquisition misses pulse time span")
    counts=int(frame.track_id.nunique())
    # Independent frame-channel check. A positive receptor image indicates a
    # recorded receptor-channel frame, without measuring delivered photon dose.
    rec=frame.groupby("time_in_seconds",sort=True)[receptor].max()
    active_seconds=rec.index[np.isfinite(rec)&(rec>0)].to_numpy(dtype=int)
    extra=np.setdiff1d(active_seconds,pulses)
    absent=np.setdiff1d(pulses,active_seconds)
    frame=frame[frame.track_id.isin(ids)]
    ij=(np.searchsorted(ids,frame.track_id),frame.time_in_seconds.to_numpy()//60-axis[0])
    n=frame[nuc].to_numpy(float); m=frame[img].to_numpy(float)
    raw=np.full((len(ids),len(axis)),np.nan)
    adj=raw.copy()
    rn=np.full(len(n),np.nan); cn=rn.copy()
    positive=np.isfinite(n)&np.isfinite(m)&(n>0)&(m>0)
    rn[positive]=np.log(n[positive]/m[positive])
    bg=np.isfinite(n)&np.isfinite(m)&(m>background)
    cn[bg]=np.log(np.maximum(n[bg]-background,.03*background)/(m[bg]-background))
    raw[ij]=rn
    adj[ij]=cn
    data=dict(time=axis,track=ids,y=raw,light=np.isin(axis,pulses//60).astype(np.int8),
              y_background_corrected=adj,y_author_log_translocation=-adj,pulse_seconds=pulses,
              receptor_frame_seconds=active_seconds)
    return data,dict(all_exported_track_ids=counts,selected_ids=len(ids),time_start_min=int(axis[0]),
                     time_end_min=int(axis[-1]),finite_raw=int(np.isfinite(raw).sum()),
                     finite_corrected=int(np.isfinite(adj).sum()),missing_raw=int(np.isnan(raw).sum()),
                     receptor_frame_seconds_outside_yaml=extra.tolist(),pulses_without_positive_receptor_frame=absent.tolist())


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--replicate",type=int,choices=(1,2),default=1,
                     help="Select the registered untreated well within each date. Well 2 writes under OUT/rep2.")
    cli.add_argument("--raw-cache",type=Path,help="Shared cache of metadata and original selected members. Default OUT/raw.")
    args=cli.parse_args()
    dest=args.out if args.replicate==1 else args.out/"rep2"
    dest.mkdir(parents=True,exist_ok=True)
    cache=args.raw_cache if args.raw_cache is not None else args.out/"raw"
    manifest=dict(doi="10.5281/zenodo.15282876",license="CC-BY-4.0",url=URL,
        whole_zip_bytes=SIZE,registered_whole_zip_md5="7bc501d2a9d5597c1fcb2e4c155337ac",
        selected_repetition=args.replicate,
        unit="one untreated tracked well per date; two wells from the same date share the registered light schedule",
        joint_evaluation_unit="first average each well's eligible windows/tracks, then average wells within date, then equal-weight dates",
        inclusion="lowest 96 numeric IDs in selected exported well; no receptor/activity/track-duration selection",
        light="registered 488 nm optoFGFR exposure on acquisition minute t; sub-minute reporter/light order unresolved",
        y="log(nuclear ERK-KTR intensity / whole-frame ERK-KTR intensity), uncentered, positive raw intensities",
        y_background_corrected="log(max(nuclear-B, 0.03*B)/(whole_frame-B)); authors' log_translocation has opposite sign",
        output_scope="BEAS-2B ERK-KTR-mCherry; calcineurin contributes to this reporter in this cell background",
        normalization="Same mathematical raw log ratio as old MCF10A; absolute sensor scale and biological specificity can differ",
        dates={})
    schedules=[]
    with ArchiveReader() as remote, zipfile.ZipFile(remote) as z:
        for date in DATES:
            exp=PurePosixPath(ROOT)/(date+"-BEAS2B")
            raw=cache/date
            meta_path=raw/"metadata.yaml"
            meta_src=materialize(z,exp/"metadata.yaml",meta_path)
            meta=yaml.safe_load(meta_path.read_text(encoding="utf8"))
            controls,pulses=select(meta,date)
            chosen=next(w for w in controls if w["repetition"]==args.replicate)
            qual=PurePosixPath(chosen["path_tracks"])
            if qual.parent!=PurePosixPath("01-tracking-16bit") or not qual.name.endswith("-tracks_small.csv.gz"):
                raise ValueError("Unexpected control track member")
            file=raw/qual.name
            src=materialize(z,exp/qual,file)
            bg=float(meta["ERKKTR_background"])
            if not np.isfinite(bg) or bg<=0:
                raise ValueError("Expected manual reporter background")
            data,facts=panel(file,pulses,bg)
            np.savez_compressed(dest/(date+".npz"),**data)
            sequence=",".join(map(str,pulses))
            digest=hashlib.sha256(sequence.encode("ascii")).hexdigest()
            schedules.append(digest)
            manifest["dates"][date]=dict(metadata=meta_src,tracks=src,registered_untreated_wells=controls,
                all_wells=len(meta["wells"]),selected_repetition=chosen["repetition"],
                exposition_seconds=chosen["exposition"],reporter_background=bg,pulse_minutes=(pulses//60).tolist(),
                pulse_sequence_sha256=digest,pulses=len(pulses),**facts)
            print(date,len(data["track"]),len(data["time"]),len(pulses),flush=True)
    manifest["independent_dates"]=len(DATES)
    manifest["distinct_pulse_sequences"]=len(set(schedules))
    (dest/"summary.json").write_text(json.dumps(manifest,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
