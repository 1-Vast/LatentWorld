from __future__ import annotations
from pathlib import Path
import hashlib
import numpy as np


def sha256_file(path):
    """Chunked hashing, compatible with Python 3.10 (no hashlib.file_digest)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class NpyMap:
    """Explicit mmap lifetime for Windows-safe release.

    Views must NOT outlive the with block. This is an additive resource utility,
    not a claimed patch of v5 Archive (its source was not provided this turn).
    """
    def __init__(self, path):
        self.path, self.array = Path(path), None

    def __enter__(self):
        if self.array is not None:
            raise RuntimeError("Mapping is already open")
        self.array = np.load(self.path, mmap_mode="r", allow_pickle=False)
        return self.array

    def close(self):
        if self.array is not None:
            mapping = getattr(self.array, "_mmap", None)
            if mapping is not None:
                mapping.close()
            self.array = None

    def __exit__(self, exc_type, exc, tb):
        self.close()
