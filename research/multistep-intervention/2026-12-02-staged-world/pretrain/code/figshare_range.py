"""Read addressed slices of publisher-hosted HDF5 files."""

import hashlib
import io
import time
from functools import lru_cache

import requests


class FigshareFile(io.RawIOBase):
    def __init__(self, key, size, block=2**20, limit=200_000_000):
        super().__init__()
        self.key, self.size, self.block, self.limit = key, size, block, limit
        self.cursor, self.bytes = 0, 0
        self.session = requests.Session()
        self.receipts = {}
        self._fetch_cached = lru_cache(maxsize=16)(self._fetch)

    def _fetch(self, first):
        last = min(first + self.block, self.size) - 1
        requested = last - first + 1
        if self.bytes + requested > self.limit:
            raise ValueError(f"Figshare file {self.key} exceeded its slice allowance")
        url = f"https://api.figshare.com/v2/file/download/{self.key}?slice={first}-{last}"
        error = None
        for attempt in range(3):
            retry = "" if attempt == 0 else f"&fresh={time.time_ns()}"
            try:
                with self.session.get(url + retry, headers={"Range": f"bytes={first}-{last}"},
                                      stream=True, timeout=(15, 35)) as response:
                    expected = f"bytes {first}-{last}/{self.size}"
                    if response.status_code != 206 or response.headers.get("Content-Range") != expected:
                        raise OSError(f"Figshare file {self.key}: invalid range {response.status_code} {first}-{last}")
                    self.bytes += requested
                    value = response.raw.read(requested)
                    if len(value) != requested:
                        raise OSError(f"Figshare file {self.key}: incomplete range {first}-{last}")
                    break
            except (OSError, requests.RequestException) as exc:
                error = exc
                if self.bytes + requested > self.limit or attempt == 2:
                    raise error
        self.receipts[f"{first}-{last}"] = hashlib.sha256(value).hexdigest()
        return value

    def seek(self, offset, whence=0):
        if whence == 0:
            self.cursor = offset
        elif whence == 1:
            self.cursor += offset
        elif whence == 2:
            self.cursor = self.size + offset
        else:
            raise ValueError(whence)
        return self.cursor

    def tell(self):
        return self.cursor

    def read(self, size=-1):
        end = self.size if size == -1 else min(self.cursor + size, self.size)
        pieces = []
        while self.cursor < end:
            first = self.cursor // self.block * self.block
            block = self._fetch_cached(first)
            stop = min(end, first + len(block))
            pieces.append(block[self.cursor - first:stop - first])
            self.cursor = stop
        return b"".join(pieces)

    def readinto(self, buffer):
        value = self.read(len(buffer))
        buffer[:len(value)] = value
        return len(value)

    def close(self):
        self.session.close()
        self._fetch_cached.cache_clear()
        super().close()
