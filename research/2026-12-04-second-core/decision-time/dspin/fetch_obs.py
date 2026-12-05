"""Read the authors' condition and subtype columns via checked HTTP byte ranges."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import io
import os
import subprocess
import h5py


URL = "https://data.caltech.edu/records/6wfep-c2k43/files/dosage_combination_raw_counts.h5ad"
SIZE = 774494719
PAGE = 65536
CACHE = Path("pages")


def page(i):
    start = i * PAGE
    end = min(SIZE, start + PAGE) - 1
    target = CACHE / str(i)
    if target.exists():
        return target.read_bytes()
    part = CACHE / f"{i}.{os.getpid()}.part"
    headers = part.with_suffix(".headers")
    for attempt in range(5):
        ret = subprocess.run(["curl", "-fsSL", "--max-time", "32", "-r",
                              f"{start}-{end}", "-D", str(headers),
                              URL + f"?page={i}-{attempt}", "-o", str(part)],
                             capture_output=True)
        if ret.returncode == 0 and part.stat().st_size == end - start + 1:
            if f"content-range: bytes {start}-{end}/{SIZE}" in headers.read_text().lower():
                part.replace(target)
                return target.read_bytes()
    raise OSError(f"Could not validate page {i}")


class Remote(io.RawIOBase):
    def __init__(self):
        self.pos = 0

    def seek(self, offset, whence=0):
        self.pos = (0, self.pos, SIZE)[whence] + offset
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, dest):
        first = self.pos // PAGE
        end = min(self.pos + len(dest), SIZE)
        if end <= self.pos:
            return 0
        with ThreadPoolExecutor(10) as pool:
            parts = list(pool.map(page, range(first, (end - 1) // PAGE + 1)))
        data = b"".join(parts)[self.pos % PAGE:self.pos % PAGE + end - self.pos]
        dest[:len(data)] = data
        self.pos = end
        return len(data)


if __name__ == "__main__":
    import json
    from collections import Counter

    CACHE.mkdir(exist_ok=True)
    with h5py.File(Remote(), "r") as handle:
        obs = handle["obs"]
        print("obs keys", list(obs), flush=True)
        for name, field in obs.items():
            if isinstance(field, h5py.Group):
                print(name, field["categories"].shape, flush=True)
        all_fields = {}
        for name, field in obs.items():
            if isinstance(field, h5py.Group) and len(field["categories"]) < 600:
                labels = list(field["categories"].asstr()[:]) if field["categories"].dtype.kind in "OSU" else list(map(str,field["categories"][:]))
                all_fields[name] = [labels[n] if n >= 0 else "NA" for n in field["codes"][:]]
                print(name, labels[:9], flush=True)
            elif isinstance(field, h5py.Dataset) and name != "_index" and field.dtype.kind in "OUS":
                all_fields[name] = list(field.asstr()[:])
        with open("obs.json", "w") as out:
            json.dump(all_fields,out)
