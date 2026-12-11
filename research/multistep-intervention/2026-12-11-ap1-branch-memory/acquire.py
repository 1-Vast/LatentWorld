"""Acquire the pinned AP-1 source-data archive from the NLM Open Data mirror."""

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


BASE = "https://pmc-oa-opendata.s3.amazonaws.com/PMC13168276.1/"
ASSETS = {"41467_2026_70862_MOESM4_ESM.zip": 15061232, "PMC13168276.1.xml": 208314}


def receive(folder, name, expected):
    path = folder / name
    if not path.is_file():
        part = folder / (name + ".part")
        with urlopen(BASE + name, timeout=45) as response, part.open("wb") as f:
            assert response.status == 200
            if response.headers.get("Content-Length") is not None:
                assert int(response.headers["Content-Length"]) == expected
            left = expected
            while left:
                buf = response.read(min(1 << 20, left))
                if not buf:
                    raise ValueError(f"Short response for {name}")
                f.write(buf)
                left -= len(buf)
            assert not response.read(1), name
        assert part.stat().st_size == expected
        if path.suffix == ".zip":
            with ZipFile(part) as z:
                assert z.testzip() is None
        part.replace(path)
    assert path.stat().st_size == expected
    result = dict(url=BASE+name, bytes=expected, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if path.suffix == ".zip":
        with ZipFile(path) as z:
            assert z.testzip() is None
            result["members"] = [{"name": member.filename, "size": member.file_size,
                                  "crc32": f"{member.CRC:08x}"} for member in z.infolist()]
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    out = p.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    manifest = {name: receive(out, name, expected) for name, expected in ASSETS.items()}
    (out/"source_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n", encoding="utf-8")
