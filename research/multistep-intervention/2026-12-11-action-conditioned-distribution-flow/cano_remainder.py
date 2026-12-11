"""Complete the registered Cano count-matrix member in an independent staging area."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import zlib

import requests

from prepare_cano import ARCHIVE_BYTES, BASE, MEMBERS, crc, single


MEMBER = "raw_UMIs.mtx"
BLOCK = 8 << 20


def prefix_snapshot(source, target, length):
    if target.is_file() and target.stat().st_size == length:
        return
    partial = target.with_suffix(".part")
    with source.open("rb") as reader, partial.open("wb") as writer:
        remaining = length
        while remaining:
            data = reader.read(min(1 << 20, remaining))
            if not data:
                raise ValueError("The current partial member has fewer bytes than the snapshot")
            writer.write(data)
            remaining -= len(data)
    partial.replace(target)


def range_part(directory, archive, data_offset, interval):
    start, end = interval
    path = directory / f"{start:012d}.deflate"
    have = path.stat().st_size if path.is_file() else 0
    if have == end - start:
        return path
    if have > end - start:
        raise ValueError(f"Unexpected range size for {path.name}")
    span = f"{data_offset+start+have}-{data_offset+end-1}"
    with requests.get(BASE + archive, headers={"Range": "bytes=" + span, "Accept-Encoding": "identity"},
                      stream=True, timeout=(45, 180)) as response:
        response.raise_for_status()
        if response.status_code != 206 or response.headers.get("Content-Range") != (
            f"bytes {span}/{ARCHIVE_BYTES[archive]}"
        ):
            raise ValueError("Response is not the expected registered archive range")
        with path.open("ab") as writer:
            for data in response.iter_content(1 << 18):
                writer.write(data)
    if path.stat().st_size != end - start:
        raise ValueError(f"Incomplete range {span}")
    return path


def unpack(parts, output, expanded, expected):
    temporary = output.with_suffix(".expanded.part")
    compression = zlib.decompressobj(-15)
    with temporary.open("wb") as writer:
        for path in parts:
            with path.open("rb") as reader:
                for data in iter(lambda: reader.read(1 << 20), b""):
                    writer.write(compression.decompress(data))
        writer.write(compression.flush())
    if not compression.eof or temporary.stat().st_size != expanded or crc(temporary) != expected:
        raise ValueError("Combined member differs from the published size or CRC")
    temporary.replace(output)


def run(source, staging, panel, prefix_bytes):
    staging.mkdir(parents=True, exist_ok=True)
    panel.mkdir(parents=True, exist_ok=True)
    archive, offset, packed, expanded, expected = MEMBERS[MEMBER]
    if not 0 < prefix_bytes < packed:
        raise ValueError("The confirmed snapshot has an invalid length")
    matrix = staging / MEMBER
    if not (matrix.is_file() and matrix.stat().st_size == expanded and crc(matrix) == expected):
        published = source / MEMBER
        if published.is_file() and published.stat().st_size == expanded and crc(published) == expected:
            matrix.hardlink_to(published)
        else:
            prefix = staging / "original_prefix.deflate"
            prefix_snapshot(source / (MEMBER + ".deflate.part"), prefix, prefix_bytes)
            intervals = [(start, min(start+BLOCK, packed)) for start in range(prefix_bytes, packed, BLOCK)]
            with ThreadPoolExecutor(max_workers=5) as pool:
                parts = list(pool.map(lambda span: range_part(staging, archive, offset, span), intervals))
            unpack([prefix, *parts], matrix, expanded, expected)
    for name in ("metadata.txt", "genes.tsv", "barcodes.tsv", "Supplementary_Data_5.xlsx"):
        if (source / name).is_file() and not (staging / name).is_file():
            shutil.copyfile(source / name, staging / name)
    evidence = {"source": BASE+archive, "expanded_bytes": expanded, "crc32": f"{expected:08x}",
                "snapshot_bytes": prefix_bytes, "panel": single(staging, panel)}
    (panel / "parallel_manifest.json").write_text(json.dumps(evidence, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("staging", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("prefix_bytes", type=int)
    args = parser.parse_args()
    run(args.source, args.staging, args.panel, args.prefix_bytes)
