"""Read five fixed, CRC-checked members of the authors' live-imaging archive."""
import argparse
import csv
import hashlib
import io
import json
import struct
import zipfile
import zlib
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
URL = "https://zenodo.org/records/7808385/files/Nalecz-Jawecki_et_al--Source_Data.zip"
SIZE = 723609060


def read_slice(start, end):
    with requests.get(URL, params={"download": 1, "slice": f"{start}-{end}"},
                      headers={"Range": f"bytes={start}-{end}"}, stream=True,
                      timeout=(15, 90)) as response:
        response.raise_for_status()
        if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{SIZE}":
            raise ValueError("The server did not return the exact requested archive slice")
        data = response.content
    assert len(data) == end - start + 1
    return data


def member(info, tail_start):
    start = tail_start + info.header_offset
    header = read_slice(start, start + 29)
    assert header[:4] == b"PK\x03\x04" and info.compress_type == zipfile.ZIP_DEFLATED
    name_size, extra_size = struct.unpack_from("<HH", header, 26)
    offset = start + 30 + name_size + extra_size
    packed = read_slice(offset, offset + info.compress_size - 1)
    csv = zlib.decompress(packed, -15)
    assert len(csv) == info.file_size and zlib.crc32(csv) == info.CRC
    return csv


def panel(content):
    tracks, pulses = {}, {}
    for row in csv.DictReader(io.TextIOWrapper(io.BytesIO(content), encoding="utf-8-sig")):
        track, time = int(row["track_id"]), int(row["time_in_minutes"])
        pulse = row["is_light_pulse"].strip().lower()
        assert pulse in ("0", "1", "false", "true")
        light = int(pulse in ("1", "true"))
        assert pulses.setdefault(time, light) == light
        series = tracks.setdefault(track, {})
        assert time not in series
        nuclear = float(row["nuc_ERKKTR_intensity_mean"] or "nan")
        image = float(row["img_ERKKTR_intensity_mean"] or "nan")
        series[time] = np.log(nuclear / image) if nuclear > 0 and image > 0 else np.nan
    axis = np.arange(min(pulses), max(pulses) + 1)
    # Exported track IDs may already reflect offline acquisition/quality selection.
    ids = np.array(sorted(tracks)[:96])
    signal = np.array([[tracks[k].get(t, np.nan) for t in axis] for k in ids], dtype=np.float32)
    return {"time": axis, "track": ids, "y": signal,
            "light": np.array([pulses[t] for t in axis], dtype=np.int8)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--position", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    start = SIZE - 65536
    archive = zipfile.ZipFile(io.BytesIO(read_slice(start, SIZE - 1)))
    inputs, receipt = {}, []
    for rep in (range(1, 6) if args.position == 1 else (4, 5)):
        name = f"binary_rep{rep}_pos{args.position:02d}_period10.csv"
        key, = [n for n in archive.namelist() if n.endswith("/" + name)]
        info = archive.getinfo(key)
        csv = member(info, start)
        values = panel(csv)
        inputs.update({f"r{rep}_{k}": v for k, v in values.items()})
        item = {"member": key, "archive_crc32": format(info.CRC, "08x"),
                "csv_sha256": hashlib.sha256(csv).hexdigest(), "shape": list(values["y"].shape),
                "pulse_times": values["time"][values["light"] == 1].tolist()}
        print(name, item["shape"], item["pulse_times"], flush=True)
        receipt.append(item)
    prefix = "" if args.position == 1 else "complement-"
    np.savez_compressed(out / f"{prefix}panel.npz", **inputs)
    (out / f"{prefix}source.json").write_text(json.dumps({"doi": "10.5281/zenodo.7808385",
        "zip_bytes": SIZE, "location": URL, "sources": receipt}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
