"""Check the original fluorescence traces against the journal's Figure 5 archive."""
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np

from audit import load_raw


def main():
    archive = Path("fig5.zip")
    results = []
    with zipfile.ZipFile(archive) as zipped:
        for entry in zipped.namelist():
            if not entry.startswith("Figure5/") or not entry.endswith("_master_fluorescence_results.xlsx"):
                continue
            payload = zipped.read(entry)
            official = load_raw(io.BytesIO(payload))
            source = Path("authors/Validation/_Excel")/Path(entry).name
            matching = np.isclose(official,load_raw(source),rtol=0,atol=0,equal_nan=True)
            results.append(dict(member=entry,sha256=hashlib.sha256(payload).hexdigest(),
                                compared=int(matching.size),identical=int(matching.sum())))
    assert results
    Path("publisher.json").write_text(json.dumps(dict(archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                                                     sheets=results),indent=2))


if __name__=="__main__":
    main()
