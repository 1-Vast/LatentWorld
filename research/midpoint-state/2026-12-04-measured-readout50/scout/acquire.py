"""Retrieve primary articles and their small study-specific supplements on the experiment host."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import requests


ROOT = Path("raw")
BUCKET = "https://pmc-oa-opendata.s3.amazonaws.com/"
PAPERS = sys.argv[1:] or ["PMC10762103", "PMC7174377", "PMC13261651"]


def acquire(key):
    target = ROOT / key
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        r = requests.get(BUCKET + key, timeout=90)
        r.raise_for_status()
        target.write_bytes(r.content)
    raw = target.read_bytes()
    out = {"url": BUCKET + key, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}
    if key.endswith("xlsx"):
        with ZipFile(target) as f:
            root = ET.fromstring(f.read("xl/workbook.xml"))
            out["sheets"] = [s.get("name") for s in root.findall(".//{*}sheet")]
    return key, out


def run():
    keys = []
    for pmc in PAPERS:
        response = requests.get(BUCKET, params={"list-type": 2, "prefix": pmc + "."}, timeout=30)
        response.raise_for_status()
        for el in ET.fromstring(response.content).findall("{*}Contents"):
            key = el.findtext("{*}Key")
            if key.endswith((".xml", ".xlsx", ".docx", ".csv", ".tsv")):
                keys.append(key)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        manifest = dict(pool.map(acquire, keys))
    Path("manifest-" + "-".join(PAPERS) + ".json").write_text(json.dumps(manifest, indent=2) + "\n")
    for key, row in manifest.items():
        print(key, row.get("sheets", [])[:12])


if __name__ == "__main__":
    run()
