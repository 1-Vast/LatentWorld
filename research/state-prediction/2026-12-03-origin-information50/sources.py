"""Acquire or verify the three official CellTag inputs. The server may reuse its checked local copies."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

EXPECTED = {
    "clone_map.csv": "3e33a75f63c2c55ef4035fd6cb15adbb81aeb8cbc0829319806559625822fc0c",
    "rna.h5": "291133bbcca79e469f0c36a2ff3203cc193dac1b8ffb4422dd25788058a42086",
    "atac.h5": "715271ac630c6d8771f102914e43c13414726d26acbc45fec2e975d06d6a83f3",
}

def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for data in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()

def main():
    raw = Path("raw")
    raw.mkdir(exist_ok=True)
    manifest = json.loads(Path("celltag_sources.json").read_text())
    for name, url in manifest.items():
        path = raw / name
        if not path.exists():
            part = raw / (name + ".download")
            with urlopen(Request(url), timeout=120) as response, part.open("wb") as writer:
                for data in iter(lambda: response.read(1024 * 1024), b""):
                    writer.write(data)
            if sha256(part) != EXPECTED[name]:
                raise ValueError("download hash mismatch: " + name)
            part.replace(path)
        if sha256(path) != EXPECTED[name]:
            raise ValueError("source hash mismatch: " + name)
        print(name, path.stat().st_size, EXPECTED[name])

if __name__ == "__main__":
    main()

